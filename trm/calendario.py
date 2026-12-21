"""Calendario de sesiones del mercado cambiario colombiano (validado contra la serie del Banrep)."""
from datetime import datetime

import holidays
import pandas as pd

from .config import HORA_FOTO, TZ

FED_RULE_START = pd.Timestamp("2003-03-01")


def session_calendar(dates):
    """Booleano por fecha: días hábiles en Colombia, sin el último día hábil del año y, desde marzo
    de 2003, sin festivos de la Fed. El fin de año se calcula sobre el año completo."""
    dates = pd.DatetimeIndex(dates)
    years = range(dates.min().year, dates.max().year + 1)
    co = holidays.CO(years=years)
    us = holidays.US(years=years)
    fed = {d for d, name in us.items() if not ("observed" in name.lower() and d.weekday() == 4)}
    full = pd.date_range(f"{years.start}-01-01", f"{years.stop - 1}-12-31")
    bday = pd.Series([(x.weekday() < 5) and (x.date() not in co) for x in full], index=full)
    last_bday = bday[bday].groupby(bday[bday].index.year).apply(lambda s: s.index.max())
    is_fed = pd.Series([x.date() in fed for x in full], index=full)
    sess = bday & ~(is_fed & (full >= FED_RULE_START))
    sess[sess.index.isin(last_bday.values)] = False
    return sess.reindex(dates)


def sessions_from_daily(trm_vigente):
    """spot_s = TRM vigente el día s+1, para cada sesión s con TRM ya publicada.
    Excluye sesiones sin TRM nueva (contingencias) y las reporta."""
    v = trm_vigente.sort_index()
    days = pd.date_range(v.index.min(), v.index.max())
    if len(days.difference(v.index)):
        raise ValueError("Faltan días calendario en la serie de la TRM.")
    is_sess = session_calendar(days)
    change = v.ne(v.shift(1))
    change.iloc[0] = False
    prev_sess = is_sess.shift(1, fill_value=False)
    sin_trm_nueva = v.index[~change & prev_sess] - pd.Timedelta(days=1)
    fuera_calendario = v.index[change & ~prev_sess & (v.index.year > 1992)]
    sess_days = is_sess.index[is_sess]
    nxt = sess_days + pd.Timedelta(days=1)
    ok = nxt <= v.index.max()
    s = pd.DataFrame({"spot": v.reindex(nxt[ok]).values}, index=sess_days[ok])
    s.index.name = "fecha"
    s = s.drop(index=sin_trm_nueva, errors="ignore")
    return s, {"sin_trm_nueva": list(sin_trm_nueva), "fuera_calendario": list(fuera_calendario)}


def ahora_bogota():
    return datetime.now(TZ)


def proxima_sesion(ahora=None):
    """Sesión a pronosticar. Después de las 19:00 (hora de la foto): la primera sesión posterior a hoy.
    Antes de las 19:00: la primera sesión desde hoy (si hoy es sesión y ya abrió, se marca tardío)."""
    ahora = ahora or ahora_bogota()
    hoy = pd.Timestamp(ahora.date())
    cand = pd.date_range(hoy, hoy + pd.Timedelta(days=15))
    sess = cand[session_calendar(cand).values]
    if ahora.hour >= HORA_FOTO:
        objetivo = sess[sess > hoy][0]
    else:
        objetivo = sess[sess >= hoy][0]
    tardio = bool(objetivo == hoy and (ahora.hour, ahora.minute) >= (7, 30))
    return objetivo, tardio


def sesion_anterior(objetivo):
    cand = pd.date_range(objetivo - pd.Timedelta(days=15), objetivo - pd.Timedelta(days=1))
    return cand[session_calendar(cand).values][-1]
