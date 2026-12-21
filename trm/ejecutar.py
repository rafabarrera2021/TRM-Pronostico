"""Ejecución diaria: actualizar datos, completar el registro, pronosticar la próxima sesión,
vigilar la calidad de los datos y generar la página. Es idempotente: correrla varias veces el mismo
día no duplica ni altera pronósticos ya registrados."""
import json
import traceback

import numpy as np
import pandas as pd

from . import almacen, fuentes, modelo, tablero
from .calendario import ahora_bogota, proxima_sesion, sesion_anterior
from .config import DATA, DIAS_MAX_DATO_VIEJO, FEATURES, HORA_FOTO, MULTIVARIATE_START
from .datos import P, dataset, frescura, fuente_brl, inicio_fotos

REGISTRO = DATA / "registro_pronosticos.csv"
CALIB = DATA / "calibracion.csv"
ESTADO = DATA / "estado.json"


# ---------------------------------------------------------------------------
# 1. Actualización de datos (solo agrega)
# ---------------------------------------------------------------------------
def actualizar_datos(alertas):
    hoy = pd.Timestamp(ahora_bogota().date())
    desde = (hoy - pd.Timedelta(days=60)).date().isoformat()
    revisiones = []
    tareas = [
        ("trm", lambda: fuentes.trm_vigente(start=desde).to_frame()),
        ("ptax", lambda: _ptax_con_alternativa(desde, alertas).to_frame()),
        ("eeuu", lambda: fuentes.yahoo_diario(start=desde)),
    ]
    fotos_guardadas = almacen.leer(P["fotos"])
    periodo = "60d" if (not fotos_guardadas.empty and (hoy - fotos_guardadas.index.max()).days < 45) else "730d"
    tareas.append(("fotos", lambda: fuentes.yahoo_fotos(period=periodo)))
    for nombre, f in tareas:
        try:
            nuevo = f()
            if nombre == "trm":
                # La TRM debe venir completa por día calendario: se rellena solo con valores del Banrep
                nuevo = nuevo[~nuevo.index.duplicated()]
            # Datos oficiales: cualquier cambio es una revisión. Yahoo ajusta levemente barras
            # pasadas: solo se reportan cambios mayores a 0,5%.
            tol = 1e-6 if nombre in ("trm", "ptax") else 5e-3
            _, rev = almacen.agregar(P[nombre], nuevo, tol=tol)
            revisiones += [{**r, "serie": nombre} for r in rev]
        except Exception as e:  # una fuente caída no detiene el resto; si eso impide pronosticar,
            # el error se reporta más adelante (con nivel "error")
            alertas.append({"nivel": "advertencia", "msg": f"No se pudo actualizar {nombre}: {type(e).__name__}: {str(e)[:300]}"})
    try:
        ipc = fuentes.ipc_ocde()
        if len(ipc) > 400 and ipc.index.max() >= hoy - pd.Timedelta(days=150):
            ipc.to_csv(DATA / "ipc_mensual.csv")
        else:
            raise RuntimeError(f"respuesta incompleta ({len(ipc)} meses, último {ipc.index.max():%Y-%m})")
    except Exception as e:   # solo afecta la vista ajustada por inflación
        alertas.append({"nivel": "info", "msg": f"No se pudo actualizar el IPC de la OCDE (vista ajustada por inflación): {type(e).__name__}: {str(e)[:200]}"})
    for r in revisiones:
        if r["columna"].endswith("_hora_dato"):
            continue
        alertas.append({"nivel": "advertencia",
                        "msg": f"La fuente {r['serie']} cambió un dato ya guardado ({r['columna']}, {r['fecha']}): "
                               f"guardado {r['guardado']}, nuevo {r['fuente']}. Se conserva el guardado."})


COLUMNAS_PRONOSTICO = ["generado_bogota", "sesion_previa", "spot_prev", "pred_ridge_pct", "pred_ar1_pct",
                       "spot_ridge", "spot_ar1", "sigma_pct", "lo80", "hi80", "lo95", "hi95"]


def _verificar_inmutable(antes, despues):
    """Garantía del registro: un pronóstico ya guardado nunca cambia."""
    if antes.empty:
        return
    a = antes[COLUMNAS_PRONOSTICO].astype(str)
    b = despues.loc[antes.index, COLUMNAS_PRONOSTICO].astype(str)
    if not a.equals(b):
        raise RuntimeError("Se intentó modificar un pronóstico ya registrado; no se guarda nada.")


def _ptax_con_alternativa(desde, alertas):
    """Servicio principal del Banco Central de Brasil; si falla, el servicio Olinda del mismo banco,
    aceptado solo si coincide con los valores ya guardados en las fechas comunes."""
    try:
        return fuentes.ptax(start=desde)
    except Exception as e1:
        diag1 = f"{type(e1).__name__}: {str(e1)[:300]}"
    try:
        s = fuentes.ptax_olinda(start=desde)
        guardado = almacen.leer(P["ptax"])["usdbrl"].astype(float)
        comun = s.index.intersection(guardado.index)
        if len(comun) < 5:
            raise RuntimeError(f"Olinda devolvió solo {len(comun)} fechas comparables")
        dif = ((s.loc[comun] / guardado.loc[comun]) - 1).abs().max()
        if dif > 1e-4:
            raise RuntimeError(f"Olinda difiere de la serie guardada (máx. {dif:.2%}); no se usa")
        alertas.append({"nivel": "info", "msg": f"PTAX obtenida por la ruta alternativa (Olinda), verificada en {len(comun)} fechas. Falla del servicio principal: {diag1}"})
        return s
    except Exception as e2:
        raise RuntimeError(f"Servicio principal: {diag1} || Olinda: {type(e2).__name__}: {str(e2)[:300]}")


# ---------------------------------------------------------------------------
# 2. Completar el registro con la TRM real
# ---------------------------------------------------------------------------
def completar_registro(sesiones_df):
    reg = almacen.leer(REGISTRO)
    if reg.empty:
        return reg
    calib = almacen.leer(CALIB)
    nuevos_calib = []
    for s, row in reg[reg["spot_real"].isna()].iterrows():
        if s not in sesiones_df.index:
            continue
        real = float(sesiones_df.loc[s, "spot"])
        r_real = 100 * np.log(real / row["spot_prev"])
        reg.loc[s, "spot_real"] = real
        reg.loc[s, "r_real_pct"] = r_real
        for m in ("ridge", "ar1"):
            reg.loc[s, f"error_{m}_pesos"] = real - row[f"spot_{m}"]
        reg.loc[s, "error_rw_pesos"] = real - row["spot_prev"]
        reg.loc[s, "dentro80"] = float(row["lo80"] <= real <= row["hi80"])
        reg.loc[s, "dentro95"] = float(row["lo95"] <= real <= row["hi95"])
        if s not in calib.index:
            nuevos_calib.append({"fecha": s, "r": r_real, "pred_ridge": row["pred_ridge_pct"],
                                 "pred_ar1": row["pred_ar1_pct"], "sigma": row["sigma_pct"],
                                 "score": abs(r_real - row["pred_ridge_pct"]) / row["sigma_pct"],
                                 "origen": "en_vivo"})
    _verificar_inmutable(almacen.leer(REGISTRO), reg)
    reg.to_csv(REGISTRO)
    if nuevos_calib:
        almacen.agregar(CALIB, pd.DataFrame(nuevos_calib).set_index("fecha"))
    return reg


# ---------------------------------------------------------------------------
# 3. Pronóstico de la próxima sesión
# ---------------------------------------------------------------------------
def pronosticar(objetivo, tardio, ahora, alertas):
    prev = sesion_anterior(objetivo)
    ds, _ = dataset(objetivo=objetivo, start=MULTIVARIATE_START)
    if prev not in ds.index or pd.isna(ds.loc[prev, "spot"]):
        return None, f"Esperando la TRM de la sesión {prev.date()} (aún no publicada)."
    r, F = modelo.construir_variables(ds)
    x_obj = F.loc[[objetivo]]
    if x_obj.isna().any(axis=None):
        faltan = list(x_obj.columns[x_obj.isna().iloc[0]])
        alertas.append({"nivel": "error", "msg": f"No se pudo pronosticar la sesión {objetivo.date()}: faltan datos de {faltan}."})
        return None, f"Faltan datos para la sesión {objetivo.date()}: {faltan}"
    train = pd.concat([r, F], axis=1).dropna()
    train = train[train.index < objetivo]
    y_tr, X_tr = train["r"], train[FEATURES]
    ridge = modelo.ajustar_ridge(y_tr, X_tr)
    pred_ridge = float(ridge.predict(x_obj.values)[0])
    coef = modelo.ajustar_ar1(y_tr, X_tr)
    pred_ar1 = float(coef[0] + coef[1] * x_obj["r_lag1"].iloc[0])
    sigma, nu, _ = modelo.sigma_garch(r[r.index < objetivo])
    calib = almacen.leer(CALIB).sort_index()
    q, regimen = modelo.cuantiles_mondrian(sigma, nu, calib["sigma"].values, calib["score"].values)
    spot_prev = float(ds.loc[prev, "spot"])
    to_pesos = lambda pct: spot_prev * np.exp(pct / 100)
    fila = {
        "generado_bogota": ahora.strftime("%Y-%m-%d %H:%M"),
        "tardio": tardio,
        "sesion_previa": prev.date().isoformat(),
        "spot_prev": spot_prev,
        "pred_ridge_pct": pred_ridge, "pred_ar1_pct": pred_ar1,
        "spot_ridge": to_pesos(pred_ridge), "spot_ar1": to_pesos(pred_ar1),
        "sigma_pct": sigma, "regimen_vol": regimen,
        "lo80": to_pesos(pred_ridge - q[0.80] * sigma), "hi80": to_pesos(pred_ridge + q[0.80] * sigma),
        "lo95": to_pesos(pred_ridge - q[0.95] * sigma), "hi95": to_pesos(pred_ridge + q[0.95] * sigma),
        "alpha_ridge": float(ridge.best_params_["m__alpha"]),
        "n_entrenamiento": len(y_tr),
        "spot_real": np.nan, "r_real_pct": np.nan,
        "error_ridge_pesos": np.nan, "error_ar1_pesos": np.nan, "error_rw_pesos": np.nan,
        "dentro80": np.nan, "dentro95": np.nan,
    }
    fr = frescura(objetivo)
    fila["datos_mercado_hasta"] = json.dumps(fr)
    fuente, ultima_ptax = fuente_brl(objetivo)
    fila["fuente_brl"] = fuente
    if fuente != "PTAX oficial":
        alertas.append({"nivel": "advertencia", "msg": f"El real brasileño usa la foto de Yahoo de las 19:00 como respaldo (última PTAX oficial: {ultima_ptax.date()}). En las pruebas, esto mueve el pronóstico en promedio 0,70 pesos."})
    # Antigüedad: ninguna variable debe quedar congelada en silencio
    for c, ult in fr.items():
        if c == "usdbrl_yahoo" or not ult:
            continue
        atraso = (prev - pd.Timestamp(ult)).days
        if atraso > DIAS_MAX_DATO_VIEJO:
            alertas.append({"nivel": "advertencia", "msg": f"El dato más reciente de {c} es del {ult}, {atraso} días antes de la sesión previa: el pronóstico usa un valor viejo."})
    return fila, None


# ---------------------------------------------------------------------------
# 4. Vigilancia de la calidad de los datos
# ---------------------------------------------------------------------------
def vigilancia(alertas, info_calendario):
    salud = {}
    recientes = [d for d in info_calendario["fuera_calendario"] if d >= pd.Timestamp.now() - pd.Timedelta(days=90)]
    if recientes:
        alertas.append({"nivel": "advertencia",
                        "msg": f"La TRM cambió en días que el calendario no marca como sesión: {[str(d.date()) for d in recientes]}. Revisar festivos."})
    # Coherencia foto propia vs barra diaria de Yahoo (bajo la convención actual, la barra fechada D+1
    # debería parecerse a la foto de D). Es solo un indicador: la herramienta usa las fotos.
    try:
        import yfinance as yf
        fotos = almacen.leer(P["fotos"])[["usdmxn", "usdclp"]].astype(float)
        d = yf.download(["MXN=X", "CLP=X", "^GSPC"], period="200d", auto_adjust=False, progress=False)["Close"]
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        for col, tk in (("usdmxn", "MXN=X"), ("usdclp", "CLP=X")):
            a = fotos[col].dropna()
            rf = np.log(a).diff()
            sp = np.log(d["^GSPC"]).diff()
            j = pd.concat([rf, sp], axis=1, join="inner").dropna().iloc[-120:]
            c_mismo = j.iloc[:, 0].corr(j.iloc[:, 1])
            salud[f"corr_foto_{col}_SP_mismo_dia"] = round(float(c_mismo), 3)
            if abs(c_mismo) < 0.10 and col == "usdmxn":
                alertas.append({"nivel": "advertencia",
                                "msg": f"La foto de {col} casi no se correlaciona con el S&P del mismo día ({c_mismo:.2f}). Posible problema de horario en Yahoo."})
    except Exception as e:
        alertas.append({"nivel": "advertencia", "msg": f"No se pudo calcular la vigilancia de fotos: {type(e).__name__}"})
    return salud


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------
def main():
    ahora = ahora_bogota()
    alertas, estado = [], {"ejecutado_bogota": ahora.strftime("%Y-%m-%d %H:%M")}
    try:
        actualizar_datos(alertas)
        from .datos import sesiones
        ses, info = sesiones()
        reg = completar_registro(ses)
        objetivo, tardio = proxima_sesion(ahora)
        estado["sesion_objetivo"] = objetivo.date().isoformat()
        if not reg.empty and objetivo in reg.index:
            estado["pronostico"] = "ya registrado (no se modifica)"
        elif objetivo in ses.index:
            estado["pronostico"] = ("pendiente: la TRM de hoy ya se publicó; el pronóstico de la próxima sesión "
                                    f"se genera después de las {HORA_FOTO}:00, cuando exista la foto de las divisas.")
        else:
            fila, motivo = pronosticar(objetivo, tardio, ahora, alertas)
            if fila is None:
                estado["pronostico"] = "pendiente: " + motivo
                alertas.append({"nivel": "info", "msg": motivo})
            else:
                nuevo = pd.DataFrame([fila], index=pd.DatetimeIndex([objetivo], name="sesion"))
                antes = almacen.leer(REGISTRO)
                reg = pd.concat([reg, nuevo]) if not reg.empty else nuevo
                reg.index.name = "sesion"
                _verificar_inmutable(antes, reg)
                reg.to_csv(REGISTRO)
                estado["pronostico"] = "nuevo"
        estado["salud"] = vigilancia(alertas, info)
    except Exception as e:
        alertas.append({"nivel": "error", "msg": f"Fallo inesperado: {type(e).__name__}: {e}"})
        estado["traza"] = traceback.format_exc()[-2000:]
    estado["alertas"] = alertas
    ESTADO.write_text(json.dumps(estado, ensure_ascii=False, indent=2, default=str))
    tablero.generar()
    print(json.dumps({k: v for k, v in estado.items() if k != "traza"}, ensure_ascii=False, indent=2, default=str))
    if any(a["nivel"] == "error" for a in alertas):
        raise SystemExit(1)   # la ejecución falla de forma visible en GitHub


if __name__ == "__main__":
    main()
