"""Inicialización (se corre UNA vez al crear el repositorio): descarga la historia completa y
reconstruye la historia de calibración de los intervalos desde 2010 con un walk-forward."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from trm import almacen, fuentes, modelo
from trm.config import ARCHIVO_INICIO_FOTOS, CALIBRATION_START, DATA, FEATURES, MULTIVARIATE_START, REFIT_DAYS
from trm.datos import P, dataset

DATA.mkdir(exist_ok=True)
print("1/6 TRM (Banco de la República)...", flush=True)
almacen.agregar(P["trm"], fuentes.trm_vigente().to_frame())
print("2/6 PTAX (Banco Central de Brasil)...", flush=True)
almacen.agregar(P["ptax"], fuentes.ptax("1999-01-01").to_frame())
print("3/6 Series de EE. UU. (Yahoo)...", flush=True)
almacen.agregar(P["eeuu"], fuentes.yahoo_diario(start="2003-12-01"))
print("4/6 Divisas históricas corregidas y fotos de las 19:00...", flush=True)
conv = pd.read_csv(DATA / "convenciones_yahoo_historicas.csv", index_col=0)
almacen.agregar(P["divisas_hist"], fuentes.yahoo_divisas_diarias_corregidas("2003-12-01", conv))
fotos = fuentes.yahoo_fotos(period="730d")
almacen.agregar(P["fotos"], fotos)
completas = fotos[["usdmxn", "usdclp"]].dropna().index
inicio = (completas.min() + pd.Timedelta(days=7)).date().isoformat()
ARCHIVO_INICIO_FOTOS.write_text(inicio + "\n")
print(f"   Las fotos propias reemplazan a las barras diarias desde {inicio}")

print("5/6 Historia de calibración (walk-forward desde 2010; tarda unos minutos)...", flush=True)
ds, info = dataset(start=MULTIVARIATE_START)
print(f"   Sesiones sin TRM nueva excluidas: {len(info['sin_trm_nueva'])}; cambios fuera de calendario: {len(info['fuera_calendario'])}")
r, F = modelo.construir_variables(ds)
data = pd.concat([r, F], axis=1).dropna()
fechas = data.index[data.index >= CALIBRATION_START]
rows, ridge, coef, params = [], None, None, None
for i, t in enumerate(fechas):
    pos = data.index.get_loc(t)
    tr = data.iloc[:pos]
    if i % REFIT_DAYS == 0:
        ridge = modelo.ajustar_ridge(tr["r"], tr[FEATURES])
        _, _, params = modelo.sigma_garch(r[r.index < t])
    coef = modelo.ajustar_ar1(tr["r"], tr[FEATURES])
    x = data.loc[[t], FEATURES]
    pr = float(ridge.predict(x.values)[0])
    pa = float(coef[0] + coef[1] * x["r_lag1"].iloc[0])
    sig, nu, _ = modelo.sigma_garch(r[r.index < t], params=params)
    rows.append({"fecha": t, "r": float(data.loc[t, "r"]), "pred_ridge": pr, "pred_ar1": pa,
                 "sigma": sig, "score": abs(float(data.loc[t, "r"]) - pr) / sig, "origen": "historico"})
    if i % 500 == 0:
        print(f"   {i}/{len(fechas)}", flush=True)
cal = pd.DataFrame(rows).set_index("fecha")
almacen.agregar(DATA / "calibracion.csv", cal)
y = cal["r"]
print(f"   Historia simulada {cal.index.min().date()} a {cal.index.max().date()}: "
      f"RMSE Ridge/AR1 = {np.sqrt(((y-cal.pred_ridge)**2).mean()/((y-cal.pred_ar1)**2).mean()):.4f}")
print("6/6 Listo. Ahora corre: python -m trm.ejecutar")
