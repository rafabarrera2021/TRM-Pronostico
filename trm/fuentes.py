"""Descarga de datos. Todas las funciones devuelven series indexadas por la FECHA REAL de la
información (el día en que se observó), no por la etiqueta de la fuente."""
import hashlib
import io
import os
import ssl
import time

import numpy as np
import pandas as pd
import requests

from .config import HORA_FOTO, TZ, YAHOO_DIARIO, YAHOO_FOTO

HEADERS = {"User-Agent": "trm-pronostico/1.0 (+https://github.com/rafabarrera2021/TRM-Pronostico)",
           "Accept": "application/json"}

# ---------------------------------------------------------------------------
# TRM (Banco de la República, API SDMX)
# ---------------------------------------------------------------------------
SDMX_TRM_URL = "https://totoro.banrep.gov.co/sdmx/rest/data/BANREP.CIE,DF_TRM"
# El servidor del Banrep omite su certificado intermedio. Se descarga de DigiCert y se verifica su
# huella antes de usarlo; la verificación TLS nunca se desactiva.
INTERMEDIATE_URL = "https://cacerts.digicert.com/GeoTrustEVRSACAG2.crt"
INTERMEDIATE_SHA256 = "2D140F20B8A96E2B4D2F1CC5ACA5E5A1E7DC56A7491E510906960F38D2D21AEF"


def _ca_bundle(path="/tmp/ca_bundle_banrep.pem"):
    import certifi

    der = requests.get(INTERMEDIATE_URL, timeout=30).content
    fp = hashlib.sha256(der).hexdigest().upper()
    if fp != INTERMEDIATE_SHA256:
        raise RuntimeError(f"Huella inesperada del certificado intermedio: {fp}")
    base = os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE") or certifi.where()
    with open(base, encoding="utf-8") as f_in, open(path, "w", encoding="utf-8") as f_out:
        f_out.write(f_in.read().rstrip() + "\n" + ssl.DER_cert_to_PEM_cert(der))
    return path


def trm_vigente(start="1991-01-01"):
    """TRM vigente en cada día calendario."""
    r = requests.get(SDMX_TRM_URL, params={"startPeriod": start, "format": "csv"},
                     headers={"User-Agent": HEADERS["User-Agent"]}, timeout=180, verify=_ca_bundle())
    if r.status_code != 200:
        raise FuenteRechazo(f"HTTP {r.status_code} en Banrep | respuesta: {' '.join(r.text[:300].split())}")
    df = pd.read_csv(io.StringIO(r.text), usecols=["TIME_PERIOD", "OBS_VALUE"])
    s = pd.Series(df["OBS_VALUE"].values, index=pd.to_datetime(df["TIME_PERIOD"]), name="trm_vigente")
    return s.sort_index()


# ---------------------------------------------------------------------------
# USD/BRL PTAX (Banco Central do Brasil): se mide durante la sesión colombiana del mismo día
# ---------------------------------------------------------------------------
class FuenteRechazo(RuntimeError):
    """Rechazo de una fuente, con el estado HTTP y el inicio de la respuesta para diagnóstico."""


def _get(url, **kw):
    r = requests.get(url, headers=HEADERS, timeout=kw.pop("timeout", 120), **kw)
    if r.status_code != 200:
        cuerpo = " ".join(r.text[:300].split())
        raise FuenteRechazo(f"HTTP {r.status_code} en {url.split('?')[0]} | respuesta: {cuerpo}")
    return r


def ptax(start="1999-01-01", end=None, pause=1.0):
    """PTAX venta (serie SGS 1), servicio principal del Banco Central de Brasil."""
    start, end = pd.Timestamp(start), pd.Timestamp(end or pd.Timestamp.today())
    frames, y0 = [], start
    while y0 <= end:
        y1 = min(y0 + pd.DateOffset(years=10) - pd.Timedelta(days=1), end)
        r = _get("https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados",
                 params={"formato": "json", "dataInicial": y0.strftime("%d/%m/%Y"),
                         "dataFinal": y1.strftime("%d/%m/%Y")})
        if r.json():
            frames.append(pd.DataFrame(r.json()))
        y0 = y1 + pd.Timedelta(days=1)
        time.sleep(pause)
    d = pd.concat(frames)
    s = pd.to_numeric(d["valor"]).set_axis(pd.to_datetime(d["data"], format="%d/%m/%Y")).sort_index()
    return s[~s.index.duplicated()].rename("usdbrl")


def ptax_olinda(start, end=None):
    """PTAX venta desde el servicio Olinda del mismo banco (ruta alternativa). Se usa solo si sus
    valores coinciden con los ya guardados en las fechas comunes (ver ejecutar.py)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end or pd.Timestamp.today())
    url = ("https://olinda.bcb.gov.br/olinda/servico/PTAX/versao/v1/odata/"
           "CotacaoDolarPeriodo(dataInicial=@dataInicial,dataFinalCotacao=@dataFinalCotacao)")
    r = _get(url, params={"@dataInicial": f"'{start:%m-%d-%Y}'", "@dataFinalCotacao": f"'{end:%m-%d-%Y}'",
                          "$format": "json"})
    v = pd.DataFrame(r.json()["value"])
    if v.empty:
        return pd.Series(dtype=float, name="usdbrl")
    v["fecha"] = pd.to_datetime(v["dataHoraCotacao"]).dt.normalize()
    s = v.sort_values("dataHoraCotacao").groupby("fecha")["cotacaoVenda"].last()
    return s.astype(float).rename("usdbrl")


# ---------------------------------------------------------------------------
# Yahoo: series de EE. UU. (cierre del día de negociación)
# ---------------------------------------------------------------------------
def _hoy_bogota():
    return pd.Timestamp(pd.Timestamp.now(tz=TZ).date())


def yahoo_diario(start, tickers=YAHOO_DIARIO):
    import yfinance as yf

    d = yf.download(list(tickers.values()), start=start, auto_adjust=False, progress=False)["Close"]
    d = d.rename(columns={v: k for k, v in tickers.items()})
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    # Se descartan barras de fin de semana y la del día en curso (hora de BOGOTÁ): no son cierres.
    d = d[(d.index.dayofweek < 5) & (d.index < _hoy_bogota())]
    return d.where(d > 0)


# ---------------------------------------------------------------------------
# Yahoo: foto de las divisas a las 19:00 de Bogotá
# ---------------------------------------------------------------------------
def yahoo_fotos(period="730d", tickers=YAHOO_FOTO, hora=HORA_FOTO):
    """Para cada día calendario D: precio de cierre de la última barra horaria que TERMINA a las
    `hora`:00 de Bogotá de D o antes. El índice es D (la información se observó el día D)."""
    import yfinance as yf

    h = yf.download(list(tickers.values()), period=period, interval="1h", auto_adjust=False,
                    progress=False)["Close"]
    h = h.rename(columns={v: k for k, v in tickers.items()})
    h.index = pd.DatetimeIndex(h.index).tz_convert(TZ)
    fin_barra = h.index + pd.Timedelta(hours=1)          # la barra que empieza a las 18:00 cierra a las 19:00
    out = {}
    for col in h.columns:
        s = pd.Series(h[col].values, index=fin_barra).dropna()
        s = s[s > 0]
        dias = pd.date_range(s.index.min().normalize().tz_localize(None), _hoy_bogota())
        vals, horas = [], []
        for d in dias:
            corte = pd.Timestamp(d.year, d.month, d.day, hora, tz=TZ)
            prev = s[s.index <= corte]
            if len(prev) and (corte - prev.index[-1]) <= pd.Timedelta(hours=72):
                vals.append(prev.iloc[-1]); horas.append(prev.index[-1])
            else:
                vals.append(np.nan); horas.append(pd.NaT)
        out[col] = pd.Series(vals, index=dias)
        out[f"{col}_hora_dato"] = pd.Series(horas, index=dias)
    df = pd.DataFrame(out)
    # Solo días ya cerrados: la foto de hoy existe solo si ya pasaron las 19:00
    ahora = pd.Timestamp.now(tz=TZ)
    if ahora.hour < hora:
        df = df[df.index < _hoy_bogota()]
    df.index.name = "fecha"
    return df


# ---------------------------------------------------------------------------
# Convención histórica de las barras diarias de Yahoo (solo para la historia anterior a las fotos)
# ---------------------------------------------------------------------------
def yahoo_divisas_diarias_corregidas(start, convenciones):
    """Barras diarias de MXN/CLP con la tabla de convenciones congelada: en años 'dia_anterior',
    fecha real = etiqueta - 1 día. Filtro causal de errores de escala (> 3 veces el valor previo)."""
    import yfinance as yf

    d = yf.download(list(YAHOO_FOTO.values()), start=start, auto_adjust=False, progress=False)["Close"]
    d = d.rename(columns={v: k for k, v in YAHOO_FOTO.items()})
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    d = d[d.index.dayofweek < 5]
    out = {}
    for col in d.columns:
        s = filtro_escala(d[col].dropna())
        cls = pd.Series(s.index.year, index=s.index).map(convenciones[col]).fillna("ambiguo")
        sh = s[cls == "dia_anterior"]
        sh.index = sh.index - pd.Timedelta(days=1)
        new = pd.concat([s[cls != "dia_anterior"], sh]).sort_index()
        out[col] = new[~new.index.duplicated(keep="last")]
    return pd.DataFrame(out)


def filtro_escala(s, factor=3.0):
    """Elimina valores que difieren más de `factor` veces del último valor válido (causal)."""
    vals, last = s.values.astype(float).copy(), np.nan
    for i, x in enumerate(vals):
        if np.isnan(x):
            continue
        if not np.isnan(last) and abs(np.log(x / last)) > np.log(factor):
            vals[i] = np.nan
        else:
            last = x
    return pd.Series(vals, index=s.index, name=s.name)


# ---------------------------------------------------------------------------
# IPC mensual de Colombia y EE. UU. (OCDE). Solo para la vista "ajustada por inflación" de la página;
# el modelo de pronóstico no lo usa.
# ---------------------------------------------------------------------------
def ipc_ocde(start="1990-01"):
    url = "https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,/COL+USA.M.N.CPI.IX._T.N._Z"
    r = requests.get(url, params={"startPeriod": start, "dimensionAtObservation": "AllDimensions"},
                     headers={**HEADERS, "Accept": "application/vnd.sdmx.data+csv; charset=utf-8"}, timeout=180)
    if r.status_code != 200:
        raise FuenteRechazo(f"HTTP {r.status_code} en OCDE | respuesta: {' '.join(r.text[:300].split())}")
    d = pd.read_csv(io.StringIO(r.text))
    p = d.pivot_table(index="TIME_PERIOD", columns="REF_AREA", values="OBS_VALUE").sort_index()
    p.index = pd.to_datetime(p.index)
    p.index.name = "mes"
    return p.rename(columns={"COL": "col", "USA": "usa"})[["col", "usa"]]
