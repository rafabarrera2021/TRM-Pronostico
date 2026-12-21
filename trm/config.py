"""Parámetros de la herramienta. Todo lo que cambia el modelo está aquí y en el protocolo."""
import os
from pathlib import Path
from zoneinfo import ZoneInfo

RAIZ = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TRM_DATA_DIR", RAIZ / "data"))   # sobrescribible en pruebas
DOCS = RAIZ / "docs"
TZ = ZoneInfo("America/Bogota")

# Hora de la foto de las divisas de Yahoo (último precio a esta hora del día anterior a la sesión).
# Coincide con la convención "día anterior" identificada en la historia (cierre de Londres).
HORA_FOTO = 19
# Desde aquí las divisas de Yahoo vienen de las fotos propias; antes, de la serie diaria corregida.
# Se fija en la inicialización con la primera foto disponible y luego no cambia.
ARCHIVO_INICIO_FOTOS = DATA / "inicio_fotos.txt"

MULTIVARIATE_START = "2004-01-01"
CALIBRATION_START = "2010-01-01"   # inicio de la historia de puntajes para los intervalos
REFIT_DAYS = 21                     # en la herramienta se reestima en cada ejecución (barato)

YAHOO_DIARIO = {          # series de EE. UU.: fechadas por el día de negociación, regla conservadora
    "dxy": "DX-Y.NYB",
    "vix": "^VIX",
    "ust10": "^TNX",
    "wti": "CL=F",
}
YAHOO_FOTO = {"usdmxn": "MXN=X", "usdclp": "CLP=X", "usdbrl_yahoo": "BRL=X"}   # divisas: foto de las 19:00
# usdbrl_yahoo solo se usa como RESPALDO si la PTAX oficial no está disponible
DIAS_MAX_DATO_VIEJO = 3   # alerta si una variable tiene datos más viejos que la sesión previa por más de esto

FEATURES = ["r_lag1", "r_lag2", "r_lag3", "r_lag4", "r_lag5", "vol20", "dias_desde_sesion_previa",
            "dow_1", "dow_2", "dow_3", "dow_4",
            "ret_wti", "ret_usdclp", "ret_dxy", "ret_usdmxn", "ret_usdbrl", "d_ust10", "d_log_vix", "log_vix"]

# Vigilancia
VENTANA_MARCADOR = 120   # sesiones para el marcador móvil Ridge vs AR(1)
