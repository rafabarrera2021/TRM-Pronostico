"""Construye el dataset por sesión a partir de los datos guardados en data/.

Regla central: cada sesión s recibe solo información con fecha real ESTRICTAMENTE anterior a s.
"""
import numpy as np
import pandas as pd

from . import almacen
from .calendario import sessions_from_daily
from .config import ARCHIVO_INICIO_FOTOS, DATA

P = {
    "trm": DATA / "trm_vigente.csv",
    "eeuu": DATA / "mercado_eeuu.csv",
    "ptax": DATA / "ptax.csv",
    "fotos": DATA / "fotos_divisas_19h.csv",
    "divisas_hist": DATA / "divisas_historicas_corregidas.csv",
}


def inicio_fotos():
    return pd.Timestamp(ARCHIVO_INICIO_FOTOS.read_text().strip())


def mercado_real(usar_respaldo_brl=False):
    """Variables de mercado por fecha real de observación. Con usar_respaldo_brl, las fechas posteriores
    a la última PTAX oficial se completan con la foto de Yahoo de las 19:00 del real."""
    eeuu = almacen.leer(P["eeuu"])
    ptax = almacen.leer(P["ptax"])
    fotos_todo = almacen.leer(P["fotos"])
    fotos = fotos_todo[["usdmxn", "usdclp"]]
    hist = almacen.leer(P["divisas_hist"])
    t0 = inicio_fotos()
    divisas = pd.concat([hist[hist.index < t0], fotos[fotos.index >= t0]]).sort_index()
    divisas = divisas[~divisas.index.duplicated(keep="last")]
    # Respaldo del real: después de la última PTAX oficial, se usa la foto de las 19:00 de Yahoo
    brl = ptax["usdbrl"].astype(float).dropna()
    if usar_respaldo_brl and "usdbrl_yahoo" in fotos_todo:
        fb = pd.to_numeric(fotos_todo["usdbrl_yahoo"], errors="coerce").dropna()
        fb = fb[fb.index > brl.index.max()]
        brl = pd.concat([brl, fb])
    m = eeuu.join(brl.rename("usdbrl").to_frame(), how="outer").join(divisas, how="outer").sort_index()
    m.index.name = "fecha_real"
    m = m.apply(pd.to_numeric, errors="coerce")
    m = m.where(m > 0)
    # Filtro causal de errores de escala (no aplica a UST10 ni VIX, cuyos niveles pueden triplicarse)
    from .fuentes import filtro_escala
    for c in ("usdmxn", "usdclp", "dxy", "wti", "usdbrl"):
        if c in m:
            v = filtro_escala(m[c].dropna())
            m[c] = v.reindex(m.index)
    return m


def sesiones():
    v = almacen.leer(P["trm"])["trm_vigente"].astype(float)
    return sessions_from_daily(v)


def dataset(objetivo=None, start="2004-01-01"):
    """Dataset por sesión desde `start`. Si se da `objetivo` (sesión aún sin TRM), se agrega su fila
    con spot vacío; sus variables usan solo información con fecha real < objetivo."""
    s, info = sesiones()
    s = s.loc[start:]
    if objetivo is not None:
        objetivo = pd.Timestamp(objetivo)
        if objetivo in s.index:
            raise ValueError("La sesión objetivo ya tiene TRM publicada.")
        s = pd.concat([s, pd.DataFrame({"spot": [np.nan]}, index=[objetivo])])
        s.index.name = "fecha"
    respaldo = necesita_respaldo_brl(objetivo)[0] if objetivo is not None else False
    m = mercado_real(usar_respaldo_brl=respaldo).ffill(limit=5)
    left = s.reset_index().rename(columns={"index": "fecha"})
    left["fecha"] = left["fecha"].astype("datetime64[ns]")
    right = m.reset_index()
    right["fecha_real"] = right["fecha_real"].astype("datetime64[ns]")
    ds = pd.merge_asof(left.sort_values("fecha"), right.sort_values("fecha_real"),
                       left_on="fecha", right_on="fecha_real", direction="backward",
                       allow_exact_matches=False).set_index("fecha")
    assert (ds["fecha_real"] < ds.index).all(), "Fuga: dato de mercado con fecha >= sesión"
    ds = ds.rename(columns={c: f"X_{c}" for c in m.columns})
    return ds, info


def frescura(objetivo):
    """Fecha real del último dato de cada variable disponible para la sesión objetivo."""
    m = mercado_real(usar_respaldo_brl=necesita_respaldo_brl(objetivo)[0])
    m = m[m.index < pd.Timestamp(objetivo)]
    return {c: (m[c].dropna().index.max().date().isoformat() if m[c].notna().any() else None) for c in m.columns}


def necesita_respaldo_brl(objetivo):
    """El respaldo del real se usa solo si la PTAX oficial está vencida: más de DIAS_MAX_DATO_VIEJO días
    más vieja que la sesión previa al objetivo (un festivo brasileño de un día no lo activa)."""
    from .calendario import sesion_anterior
    from .config import DIAS_MAX_DATO_VIEJO
    ptax = almacen.leer(P["ptax"])["usdbrl"].dropna()
    ultima = ptax[ptax.index < pd.Timestamp(objetivo)].index.max()
    prev = sesion_anterior(pd.Timestamp(objetivo))
    return bool((prev - ultima).days > DIAS_MAX_DATO_VIEJO), ultima


def fuente_brl(objetivo):
    """Qué fuente alimenta el real brasileño del pronóstico de `objetivo`."""
    usa, ultima = necesita_respaldo_brl(objetivo)
    return ("foto Yahoo 19:00 (respaldo)" if usa else "PTAX oficial"), ultima
