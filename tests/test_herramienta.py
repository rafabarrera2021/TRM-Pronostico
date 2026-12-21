"""Pruebas de la herramienta. Uso: python tests/test_herramienta.py
1) calendario de la próxima sesión; 2) repetición histórica: la ruta de producción, con solo los datos
que existían la noche anterior, reproduce la simulación (misma metodología, sin fugas)."""
import os, shutil, sys, tempfile, warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
RAIZ = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp())
os.environ["TRM_DATA_DIR"] = str(TMP)
sys.path.insert(0, str(RAIZ))
import numpy as np
import pandas as pd
from trm.calendario import proxima_sesion
from trm.config import TZ

# 1. Calendario -------------------------------------------------------------
casos = [
    (datetime(2026, 12, 18, 20, 0, tzinfo=TZ), "2026-12-21", False),   # viernes noche -> lunes
    (datetime(2026, 12, 20, 21, 0, tzinfo=TZ), "2026-12-21", False),   # domingo noche -> lunes
    (datetime(2026, 12, 21, 6, 0, tzinfo=TZ), "2026-12-21", False),    # lunes madrugada -> lunes
    (datetime(2026, 12, 21, 10, 0, tzinfo=TZ), "2026-12-21", True),    # lunes ya abierto -> tardío
    (datetime(2026, 12, 30, 20, 0, tzinfo=TZ), "2027-01-04", False),   # 31-dic sin mercado, 1-ene festivo
    (datetime(2027, 1, 8, 20, 0, tzinfo=TZ), "2027-01-12", False),     # festivo de Reyes trasladado al lunes 11
    (datetime(2027, 1, 15, 20, 0, tzinfo=TZ), "2027-01-19", False),    # lunes 18: festivo de la Fed (MLK)
]
for ahora, esperado, tardio in casos:
    obj, t = proxima_sesion(ahora)
    assert obj == pd.Timestamp(esperado) and t == tardio, (ahora, obj, t)
print("1. Calendario de la próxima sesión: OK", flush=True)

# 2. Repetición histórica ---------------------------------------------------
from trm import almacen, ejecutar
from trm.config import CALIBRATION_START, REFIT_DAYS

SRC = RAIZ / "data"
cal = almacen.leer(SRC / "calibracion.csv").sort_index()
fechas = cal.index[cal.index >= CALIBRATION_START]
refit = [fechas[i] for i in range(0, len(fechas), REFIT_DAYS)]
objetivos = refit[-3:] + list(fechas[-4:-1])           # 3 días de reestimación + 3 días recientes


def preparar(objetivo):
    """Copia de data/ truncada a lo que existía la noche anterior a `objetivo`."""
    for f in TMP.glob("*"):
        f.unlink()
    for f in SRC.glob("*"):
        shutil.copy(f, TMP / f.name)
    prev_noche = objetivo - pd.Timedelta(days=1)
    reglas = {"trm_vigente.csv": objetivo, "mercado_eeuu.csv": prev_noche, "ptax.csv": prev_noche,
              "fotos_divisas_19h.csv": prev_noche}
    for nombre, hasta in reglas.items():
        df = almacen.leer(TMP / nombre)
        df[df.index <= hasta].to_csv(TMP / nombre)
    c = almacen.leer(TMP / "calibracion.csv")
    c[c.index < objetivo].to_csv(TMP / "calibracion.csv")
    for f in ("registro_pronosticos.csv", "estado.json"):
        (TMP / f).unlink(missing_ok=True)


for obj in objetivos:
    preparar(obj)
    ahora = datetime(*(obj - pd.Timedelta(days=1)).timetuple()[:3], 21, 0, tzinfo=TZ)
    fila, motivo = ejecutar.pronosticar(obj, False, ahora, [])
    assert fila is not None, motivo
    ref = cal.loc[obj]
    d_ar1 = abs(fila["pred_ar1_pct"] - ref["pred_ar1"])
    d_ridge = abs(fila["pred_ridge_pct"] - ref["pred_ridge"])
    d_sig = abs(fila["sigma_pct"] - ref["sigma"])
    es_refit = obj in refit
    print(f"   {obj.date()} {'(reestimación)' if es_refit else '(día intermedio)'}: "
          f"dif. AR(1)={d_ar1:.2e}  Ridge={d_ridge:.2e}  sigma={d_sig:.2e}", flush=True)
    assert d_ar1 < 1e-8, "El AR(1) de producción no coincide con la simulación"
    if es_refit:
        assert d_ridge < 1e-8 and d_sig < 1e-8, "Ridge/GARCH de producción no coinciden en día de reestimación"
print("2. Repetición histórica: la ruta de producción reproduce la simulación: OK")
shutil.rmtree(TMP)
