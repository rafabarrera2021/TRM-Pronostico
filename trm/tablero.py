"""Genera docs/index.html: página estática para GitHub Pages (sin dependencias del servidor)."""
import json

import numpy as np
import pandas as pd

from . import almacen
from .config import DATA, DOCS, VENTANA_MARCADOR

MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def _fecha_larga(ts):
    ts = pd.Timestamp(ts)
    return f"{DIAS[ts.dayofweek]} {ts.day} de {MESES[ts.month - 1]} de {ts.year}"


def _pesos(x, dec=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:,.{dec}f}"
    return "$" + s.replace(",", "X").replace(".", ",").replace("X", ".")


def _metricas(df, col_r="r", col_ridge="pred_ridge", col_ar1="pred_ar1"):
    """Métricas en % de retorno sobre filas completas."""
    d = df.dropna(subset=[col_r, col_ridge, col_ar1])
    if d.empty:
        return None
    y = d[col_r].values
    rm = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
    hit = lambda p: float(np.mean(np.sign(p[(y != 0) & (p != 0)]) == np.sign(y[(y != 0) & (p != 0)])))
    return {"n": len(d), "rmse_ridge": rm(d[col_ridge].values), "rmse_ar1": rm(d[col_ar1].values),
            "rmse_rw": rm(0 * y), "dir_ridge": hit(d[col_ridge].values), "dir_ar1": hit(d[col_ar1].values)}


def _ipc_relativo(dias):
    """Factor IPC_EEUU/IPC_Colombia por día, normalizado a 1 en el último mes con ambos datos.
    Si aún no hay datos de IPC, devuelve vacío y la página solo ofrece la serie nominal."""
    p = DATA / "ipc_mensual.csv"
    if not p.exists():
        return {}
    ipc = almacen.leer(p)[["col", "usa"]].astype(float).dropna()
    if ipc.empty:
        return {}
    # Interpolación log-lineal diaria entre meses (el índice mensual se ubica a mitad de mes)
    mid = ipc.index + pd.Timedelta(days=14)
    ratio = np.log(ipc["usa"].values) - np.log(ipc["col"].values)
    s = pd.Series(ratio, index=mid)
    full = s.reindex(s.index.union(dias)).interpolate(method="time").reindex(dias)
    ultimo_mes = ipc.index.max()
    full = full.ffill()                    # después del último IPC: se mantiene el último factor
    full = full.bfill()                    # antes del primer IPC (no debería ocurrir desde 1991)
    factor = np.exp(full - s.iloc[-1])
    return {"factor_real": [round(x, 6) for x in factor.values],
            "ipc_hasta": ultimo_mes.strftime("%Y-%m"),
            "ipc_desde": ipc.index.min().strftime("%Y-%m")}


def generar():
    reg = almacen.leer(DATA / "registro_pronosticos.csv")
    calib = almacen.leer(DATA / "calibracion.csv")
    trm = almacen.leer(DATA / "trm_vigente.csv")
    estado = json.loads((DATA / "estado.json").read_text()) if (DATA / "estado.json").exists() else {}
    from .datos import sesiones
    try:
        ses, _ = sesiones()
    except Exception:
        ses = pd.DataFrame(columns=["spot"])

    # --- Pronóstico vigente (el de la sesión más reciente sin TRM real) ---
    prox = None
    if not reg.empty:
        pend = reg[reg["spot_real"].isna()]
        if not pend.empty:
            s = pend.index.max()
            row = pend.loc[s]
            prox = {"sesion": _fecha_larga(s), "vigente_desde": _fecha_larga(s + pd.Timedelta(days=1)),
                    "ridge": _pesos(row["spot_ridge"]), "ar1": _pesos(row["spot_ar1"]),
                    "prev": _pesos(row["spot_prev"]), "sesion_prev": _fecha_larga(row["sesion_previa"]),
                    "cambio": ("+" if row["spot_ridge"] >= row["spot_prev"] else "−") + _pesos(abs(row["spot_ridge"] - row["spot_prev"])),
                    "lo80": _pesos(row["lo80"], 0), "hi80": _pesos(row["hi80"], 0),
                    "lo95": _pesos(row["lo95"], 0), "hi95": _pesos(row["hi95"], 0),
                    "regimen": row["regimen_vol"], "generado": row["generado_bogota"],
                    "tardio": bool(row.get("tardio", False) in (True, "True", 1)),
                    "fuente_brl": (row["fuente_brl"] if "fuente_brl" in row and isinstance(row["fuente_brl"], str) else "PTAX oficial")}

    # --- Marcador: en vivo e histórico simulado ---
    vivo = None
    if not reg.empty:
        r = reg.dropna(subset=["spot_real"])
        if not r.empty:
            m = _metricas(r.rename(columns={"r_real_pct": "r", "pred_ridge_pct": "pred_ridge", "pred_ar1_pct": "pred_ar1"}))
            vivo = {**m,
                    "mae_ridge": float(r["error_ridge_pesos"].abs().mean()),
                    "mae_ar1": float(r["error_ar1_pesos"].abs().mean()),
                    "mae_rw": float(r["error_rw_pesos"].abs().mean()),
                    "cob80": float(r["dentro80"].mean()), "cob95": float(r["dentro95"].mean()),
                    "desde": _fecha_larga(r.index.min())}
    hist = None
    if not calib.empty:
        h = calib[calib["origen"] == "historico"]
        hist = _metricas(h)
        if hist:
            hist["desde"], hist["hasta"] = str(h.index.min().date()), str(h.index.max().date())

    # --- Series para gráficos ---
    real = ses["spot"].iloc[-120:] if not ses.empty else pd.Series(dtype=float)
    pron = reg.loc[reg.index >= (real.index.min() if len(real) else pd.Timestamp("2100-01-01"))] if not reg.empty else reg
    g1 = {"real_x": [d.date().isoformat() for d in real.index], "real_y": [round(v, 2) for v in real.values],
          "p_x": [d.date().isoformat() for d in pron.index] if not pron.empty else [],
          "p_y": [round(v, 2) for v in pron["spot_ridge"]] if not pron.empty else [],
          "lo95": [round(v, 2) for v in pron["lo95"]] if not pron.empty else [],
          "hi95": [round(v, 2) for v in pron["hi95"]] if not pron.empty else [],
          "lo80": [round(v, 2) for v in pron["lo80"]] if not pron.empty else [],
          "hi80": [round(v, 2) for v in pron["hi80"]] if not pron.empty else []}
    g2 = {"x": [], "y": [], "inicio_vivo": None}
    if not calib.empty:
        c = calib.sort_index().dropna(subset=["r", "pred_ridge", "pred_ar1"])
        e_r, e_a = (c["r"] - c["pred_ridge"]) ** 2, (c["r"] - c["pred_ar1"]) ** 2
        ratio = np.sqrt(e_r.rolling(VENTANA_MARCADOR).mean() / e_a.rolling(VENTANA_MARCADOR).mean()).dropna()
        ratio = ratio.iloc[::5] if len(ratio) > 1500 else ratio
        g2 = {"x": [d.date().isoformat() for d in ratio.index], "y": [round(v, 4) for v in ratio.values],
              "inicio_vivo": (c[c["origen"] == "en_vivo"].index.min().date().isoformat()
                              if (c["origen"] == "en_vivo").any() else None)}

    payload = {"prox": prox, "vivo": vivo, "hist": hist, "g1": g1, "g2": g2,
               "estado": {k: v for k, v in estado.items() if k != "traza"},
               "ultima_trm": (_pesos(float(trm["trm_vigente"].iloc[-1])) if not trm.empty else "—"),
               "ultima_trm_fecha": (_fecha_larga(trm.index.max()) if not trm.empty else "—")}
    DOCS.mkdir(parents=True, exist_ok=True)
    if not trm.empty:
        v = trm["trm_vigente"].astype(float).sort_index()
        dias = pd.date_range(v.index.min(), v.index.max())
        v = v.reindex(dias).ffill()
        hist_json = {"inicio": dias[0].date().isoformat(), "trm": [round(x, 2) for x in v.values]}
        hist_json.update(_ipc_relativo(dias))
        (DOCS / "trm_historica.json").write_text(json.dumps(hist_json, separators=(",", ":")), encoding="utf-8")
    (DOCS / "index.html").write_text(PLANTILLA.replace("__DATOS__", json.dumps(payload, ensure_ascii=False)), encoding="utf-8")


PLANTILLA = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pronóstico diario de la TRM</title>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<style>
  .viz-root { color-scheme: light; --surface-0:#f6f6f4; --surface-1:#ffffff; --border:#e2e2de;
    --text-primary:#191919; --text-secondary:#666666; --grid:#ececea;
    --series-1:#257de0; --series-2:#f47230; --band-95:rgba(244,114,48,0.13); --band-80:rgba(244,114,48,0.24);
    --good:#0aac23; --warning:#fbb315; --critical:#dc3c3d; --info:#257de0; }
  @media (prefers-color-scheme: dark) {
    :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark; --surface-0:#111111; --surface-1:#191919;
      --border:#2e2e2e; --text-primary:#efefef; --text-secondary:#9c9c9c; --grid:#262626;
      --series-1:#338ced; --series-2:#e76624; --band-95:rgba(231,102,36,0.16); --band-80:rgba(231,102,36,0.30); }
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  .viz-root { background:var(--surface-0); color:var(--text-primary); min-height:100vh; padding:24px 16px 48px; }
  main { max-width: 1040px; margin: 0 auto; }
  h1 { font-size: 1.5rem; margin: 0 0 4px; } h2 { font-size: 1.1rem; margin: 0 0 12px; }
  .sub { color: var(--text-secondary); margin: 0 0 20px; font-size: .92rem; }
  .card { background:var(--surface-1); border:1px solid var(--border); border-radius:12px; padding:20px; margin-bottom:16px; }
  .hero { display:grid; grid-template-columns: 1.2fr 1fr; gap: 20px; align-items:center; }
  .hero .big { font-size: 2.6rem; font-weight: 700; letter-spacing:-.02em; font-variant-numeric: tabular-nums; }
  .muted { color: var(--text-secondary); font-size: .9rem; }
  .ranges div { display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid var(--border); font-variant-numeric: tabular-nums; }
  .ranges div:last-child { border-bottom:none; }
  table { width:100%; border-collapse: collapse; font-variant-numeric: tabular-nums; font-size:.92rem; }
  th, td { text-align:right; padding:8px 6px; border-bottom:1px solid var(--border); }
  th:first-child, td:first-child { text-align:left; }
  th { color: var(--text-secondary); font-weight:600; }
  .alert { display:flex; gap:10px; align-items:flex-start; padding:8px 0; border-bottom:1px solid var(--border); font-size:.92rem; }
  .alert:last-child { border-bottom:none; }
  .badge { flex:0 0 auto; font-size:.75rem; font-weight:700; padding:2px 8px; border-radius:999px; border:1px solid currentColor; }
  .b-error { color: var(--critical); } .b-advertencia { color: #b37a00; } .b-info { color: var(--info); } .b-ok { color: var(--good); }
  .chart { width:100%; height:360px; } .chart.alto { height:440px; }
  .controles { display:flex; flex-wrap:wrap; gap:12px; align-items:center; margin-bottom:10px; font-size:.9rem; }
  .controles input[type=date] { font:inherit; padding:4px 6px; border:1px solid var(--border); border-radius:6px; background:var(--surface-0); color:var(--text-primary); }
  .controles button, .segmento button { font:inherit; font-size:.85rem; padding:4px 10px; border:1px solid var(--border); border-radius:6px; background:var(--surface-0); color:var(--text-primary); cursor:pointer; }
  .controles button:hover { border-color: var(--series-1); }
  .segmento { display:inline-flex; } .segmento button { border-radius:0; } .segmento button:first-child { border-radius:6px 0 0 6px; } .segmento button:last-child { border-radius:0 6px 6px 0; border-left:none; }
  .segmento button[aria-pressed=true] { background: var(--series-1); color:#fff; border-color: var(--series-1); }
  .segmento button:disabled { opacity:.45; cursor:not-allowed; }
  button.enlace { border:none; background:none; color: var(--series-1); text-decoration: underline; padding:0; }
  .botones { display:inline-flex; flex-wrap:wrap; gap:6px; }
  .botones button[aria-pressed=true] { background: var(--series-1); color:#fff; border-color: var(--series-1); }
  .chart.bajo { height:260px; }
  .detalle { border-top:1px solid var(--border); margin-top:12px; padding-top:12px; }
  .detalle-cab { display:flex; flex-wrap:wrap; gap:12px; align-items:center; }
  .detalle-cab h3 { font-size:1rem; margin:0; }
  .campo { display:inline-flex; align-items:center; gap:6px; }
  .fecha { position:relative; display:inline-flex; align-items:center; border:1px solid var(--border); border-radius:6px; background:var(--surface-0); }
  .fecha input { font:inherit; width:7.2em; padding:4px 6px; border:none; background:transparent; color:var(--text-primary); }
  .fecha input:focus { outline:none; } .fecha:focus-within { border-color: var(--series-1); }
  .fecha input.invalida { color: var(--critical); }
  .fecha .cal-btn { border:none; background:transparent; padding:4px 6px; cursor:pointer; color:var(--text-secondary); display:flex; }
  .cal-pop { position:absolute; top:calc(100% + 6px); left:0; z-index:20; width:260px; background:var(--surface-1); border:1px solid var(--border);
             border-radius:10px; box-shadow:0 8px 24px rgba(0,0,0,.18); padding:10px; }
  .cal-nav { display:flex; align-items:center; justify-content:space-between; margin-bottom:8px; gap:6px; }
  .cal-nav button { border:none; background:none; color:var(--text-primary); cursor:pointer; font:inherit; padding:4px 6px; border-radius:6px; }
  .cal-nav button:hover:not(:disabled) { background: var(--surface-0); }
  .cal-nav button:disabled { opacity:.3; cursor:default; }
  .cal-ruta { font-weight:600; } .cal-ruta button { font-weight:600; color: var(--series-1); }
  .cal-grid { display:grid; gap:4px; } .cal-grid.c4 { grid-template-columns:repeat(4,1fr); } .cal-grid.c7 { grid-template-columns:repeat(7,1fr); }
  .cal-grid button { font:inherit; font-size:.85rem; padding:6px 0; border:1px solid transparent; border-radius:6px; background:none; color:var(--text-primary); cursor:pointer; font-variant-numeric: tabular-nums; }
  .cal-grid button:hover:not(:disabled) { background: var(--surface-0); border-color: var(--border); }
  .cal-grid button:disabled { color: var(--text-secondary); opacity:.35; cursor:default; }
  .cal-grid button.sel { background: var(--series-1); color:#fff; }
  .cal-grid .dsem { font-size:.72rem; color:var(--text-secondary); text-align:center; padding:2px 0; }
  .resumen { display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:8px; margin:6px 0 10px; }
  .resumen > div { background: var(--surface-0); border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
  .resumen .k { color: var(--text-secondary); font-size:.78rem; } .resumen .v { font-weight:700; font-variant-numeric: tabular-nums; } .resumen .f { color: var(--text-secondary); font-size:.78rem; }
  details summary { cursor:pointer; color: var(--text-secondary); font-size:.9rem; margin-top:8px; }
  @media (max-width: 720px) { .hero { grid-template-columns: 1fr; } .hero .big { font-size: 2.1rem; } }
</style>
</head>
<body>
<div class="viz-root"><main>
  <h1>Pronóstico diario de la TRM</h1>
  <p class="sub" id="sub"></p>

  <section class="card" id="hero"></section>

  <section class="card">
    <h2>TRM de las últimas sesiones y pronósticos registrados</h2>
    <div id="g1" class="chart" role="img" aria-label="TRM real y pronósticos con intervalos"></div>
    <p class="muted">Cada pronóstico se marca con un punto naranja: el tramo grueso es el intervalo del 80% y la línea delgada, el del 95%. Pasa el cursor sobre un punto para ver los valores.</p>
    <details><summary>Ver como tabla</summary><div id="t1"></div></details>
  </section>

  <section class="card">
    <h2>Historia de la TRM</h2>
    <div class="controles">
      <span class="campo">Desde <span class="fecha" id="h_desde_box"></span></span>
      <span class="campo">Hasta <span class="fecha" id="h_hasta_box"></span></span>
      <span class="botones" id="h_botones">
        <button data-r="1M">1 mes</button><button data-r="6M">6 meses</button><button data-r="1A">1 año</button>
        <button data-r="5A">5 años</button><button data-r="10A">10 años</button><button data-r="2000">Desde 2000</button><button data-r="todo">Todo</button>
      </span>
    </div>
    <div class="controles">
      <span class="segmento" id="h_tipo" role="radiogroup" aria-label="Tipo de serie">
        <button data-t="nominal" aria-pressed="true">Nominal</button><button data-t="real" aria-pressed="false" id="h_real_btn">Ajustada por inflación</button>
      </span>
      <label><input type="checkbox" id="h_log"> Escala logarítmica</label>
      <button id="h_csv" class="enlace">Descargar ventana (CSV)</button>
    </div>
    <div id="h_resumen" class="resumen"></div>
    <div id="g3" class="chart alto" role="img" aria-label="Historia completa de la TRM"></div>
    <div class="detalle">
      <div class="detalle-cab">
        <h3>Detalle reciente</h3>
        <span class="segmento" id="d_rango" role="radiogroup" aria-label="Ventana del detalle reciente">
          <button data-d="1M" aria-pressed="false">1 mes</button><button data-d="3M" aria-pressed="true">3 meses</button><button data-d="anio" aria-pressed="false">Año en curso</button>
        </span>
        <span class="muted" id="d_resumen"></span>
      </div>
      <div id="g4" class="chart bajo" role="img" aria-label="Detalle de la TRM en las últimas semanas"></div>
      <p class="muted">Este panel muestra siempre el período más reciente, sin importar la ventana elegida arriba, y sigue la vista nominal o ajustada.</p>
    </div>
    <p class="muted" id="h_nota"></p>
  </section>

  <section class="card">
    <h2>Marcador</h2>
    <div id="marcador"></div>
  </section>

  <section class="card">
    <h2>Ridge frente al AR(1): error relativo en ventana móvil</h2>
    <p class="muted">Raíz del error cuadrático medio de Ridge dividida por la del AR(1), en las últimas __VENTANA__ sesiones. Por debajo de 1, Ridge pronostica mejor.</p>
    <div id="g2" class="chart" role="img" aria-label="Cociente de errores Ridge sobre AR(1) en ventana móvil"></div>
  </section>

  <section class="card">
    <h2>Salud de los datos</h2>
    <div id="salud"></div>
  </section>

  <section class="card muted">
    <h2 style="color:var(--text-primary)">Cómo leer esta página</h2>
    <p>La TRM de una sesión se calcula con las operaciones de ese día (7:30 a.m. a 1:00 p.m.) y rige desde el día siguiente. El pronóstico se genera la noche anterior con información disponible hasta las 7:00 p.m.: TRM previas, divisas de la región a esa hora (fotos propias), petróleo, dólar global, VIX, tasa del Tesoro y real brasileño. Modelo: Ridge con variables de mercado; referencia: AR(1). Intervalos: AR(1)-GARCH-t calibrado por régimen de volatilidad.</p>
    <p>En la evaluación 2010-2024 el modelo redujo el error 3,2% frente a suponer que la TRM no cambia, y en 2025-2026 1,5%. Es una herramienta estadística personal, no una recomendación de compra o venta de divisas.</p>
  </section>
</div>
<script>
const D = __DATOS__;
Plotly.register({moduleType: 'locale', name: 'es', dictionary: {}, format: {
  days: ['domingo','lunes','martes','miércoles','jueves','viernes','sábado'],
  shortDays: ['dom','lun','mar','mié','jue','vie','sáb'],
  months: ['enero','febrero','marzo','abril','mayo','junio','julio','agosto','septiembre','octubre','noviembre','diciembre'],
  shortMonths: ['ene','feb','mar','abr','may','jun','jul','ago','sep','oct','nov','dic'],
  date: '%d/%m/%Y', decimal: ',', thousands: '.'}});
const CFG = {displayModeBar:false, responsive:true, locale:'es'};
// Líneas guía al pasar el cursor: horizontal punteada en el valor del punto y vertical en su fecha
const GUIA = () => ({showspikes:true, spikemode:'across', spikesnap:'hovered data', spikedash:'dot', spikethickness:1, spikecolor: css('--text-secondary')});
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const pct = (x, d=1) => (100*x).toFixed(d).replace('.', ',') + '%';
const num = (x, d=2) => x.toLocaleString('es-CO', {minimumFractionDigits:d, maximumFractionDigits:d});

document.getElementById('sub').textContent =
  `Última actualización: ${D.estado.ejecutado_bogota || '—'} (hora de Bogotá). Última TRM publicada: ${D.ultima_trm}, vigente desde el ${D.ultima_trm_fecha}.`;

// --- Pronóstico vigente ---
const hero = document.getElementById('hero');
if (D.prox) {
  const p = D.prox;
  hero.innerHTML = `<div class="hero"><div>
      <div class="muted">Pronóstico para la sesión del <b>${p.sesion}</b> (TRM vigente desde el ${p.vigente_desde})</div>
      <div class="big">${p.ridge}</div>
      <div class="muted">Cambio frente a la sesión del ${p.sesion_prev} (${p.prev}): <b>${p.cambio}</b> · AR(1): ${p.ar1}</div>
      <div class="muted">Régimen de volatilidad: ${p.regimen} · Generado: ${p.generado}${p.tardio ? ' · <b>generado tarde</b>' : ''}${p.fuente_brl !== 'PTAX oficial' ? ' · <b>real brasileño: respaldo de Yahoo</b>' : ''}</div>
    </div><div class="ranges">
      <div><span>Intervalo del 80%</span><b>${p.lo80} – ${p.hi80}</b></div>
      <div><span>Intervalo del 95%</span><b>${p.lo95} – ${p.hi95}</b></div>
      <div class="muted"><span>Probabilidad estimada de que la TRM caiga en cada rango</span></div>
    </div></div>`;
} else {
  hero.innerHTML = `<h2>Sin pronóstico pendiente</h2><p class="muted">${D.estado.pronostico || 'La herramienta aún no ha generado un pronóstico.'}</p>`;
}

// --- Gráfico 1: TRM real y pronósticos ---
function g1() {
  const g = D.g1, text = css('--text-secondary'), grid = css('--grid');
  const up = (hi) => hi.map((v, i) => v - g.p_y[i]), dn = (lo) => lo.map((v, i) => g.p_y[i] - v);
  const c2 = css('--series-2');
  const traces = [
    {x: g.real_x, y: g.real_y, mode:'lines', name:'TRM real', line:{color: css('--series-1'), width:2},
     hovertemplate:'%{x|%d %b %Y}<br>TRM real: $%{y:,.2f}<extra></extra>'},
    {x: g.p_x, y: g.p_y, mode:'markers', name:'Intervalo 95%', showlegend:false, marker:{color:'rgba(0,0,0,0)', size:1},
     error_y:{type:'data', symmetric:false, array: up(g.hi95), arrayminus: dn(g.lo95), color: c2, thickness:1.5, width:6},
     hoverinfo:'skip'},
    {x: g.p_x, y: g.p_y, mode:'markers', name:'Intervalo 80%', showlegend:false, marker:{color:'rgba(0,0,0,0)', size:1},
     error_y:{type:'data', symmetric:false, array: up(g.hi80), arrayminus: dn(g.lo80), color: c2, thickness:5, width:0},
     hoverinfo:'skip'},
    {x: g.p_x, y: g.p_y, mode:'markers', name:'Pronóstico (Ridge)',
     marker:{color: c2, size:9, line:{color: css('--surface-1'), width:2}},
     customdata: g.p_x.map((_, i) => [g.lo80[i], g.hi80[i], g.lo95[i], g.hi95[i]]),
     hovertemplate:'%{x|%d %b %Y}<br>Pronóstico: $%{y:,.2f}<br>80%: $%{customdata[0]:,.0f} – $%{customdata[1]:,.0f}<br>95%: $%{customdata[2]:,.0f} – $%{customdata[3]:,.0f}<extra></extra>'}
  ];
  Plotly.newPlot('g1', traces, {
    margin:{l:64, r:16, t:8, b:40}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
    font:{color: text, family:'system-ui'}, hovermode:'x', separators:',.',
    xaxis:{gridcolor: grid, linecolor: grid, ...GUIA()}, yaxis:{gridcolor: grid, tickprefix:'$', zeroline:false, ...GUIA()},
    legend:{orientation:'h', y:1.1, x:0}, spikedistance:-1
  }, CFG);
  // tabla accesible
  let rows = g.p_x.map((d, i) => {
    const j = g.real_x.indexOf(d);
    return `<tr><td>${d}</td><td>${num(g.p_y[i])}</td><td>${num(g.lo95[i],0)} – ${num(g.hi95[i],0)}</td><td>${j >= 0 ? num(g.real_y[j]) : '—'}</td></tr>`;
  }).reverse().join('');
  document.getElementById('t1').innerHTML = `<table><tr><th>Sesión</th><th>Pronóstico</th><th>Intervalo 95%</th><th>TRM real</th></tr>${rows || '<tr><td colspan="4">Aún no hay pronósticos registrados.</td></tr>'}</table>`;
}

// --- Marcador ---
function marcador() {
  const fila = (m, et) => !m ? '' : `<tr><td>${et}</td><td>${m.n}</td>
    <td>${num(m.rmse_ridge/m.rmse_ar1, 3)}</td><td>${num(m.rmse_ridge/m.rmse_rw, 3)}</td>
    <td>${pct(m.dir_ridge)}</td><td>${pct(m.dir_ar1)}</td>
    <td>${m.mae_ridge !== undefined ? '$' + num(m.mae_ridge) + ' / $' + num(m.mae_ar1) + ' / $' + num(m.mae_rw) : '—'}</td>
    <td>${m.cob80 !== undefined ? pct(m.cob80, 0) + ' / ' + pct(m.cob95, 0) : '—'}</td></tr>`;
  const hist = D.hist ? {...D.hist} : null;
  document.getElementById('marcador').innerHTML = `<table>
    <tr><th>Período</th><th>Sesiones</th><th>Error Ridge / AR(1)</th><th>Error Ridge / sin cambio</th>
        <th>Dirección Ridge</th><th>Dirección AR(1)</th><th>Error medio (Ridge / AR(1) / sin cambio)</th><th>Cobertura 80% / 95%</th></tr>
    ${fila(D.vivo, 'En vivo, desde el ' + (D.vivo ? D.vivo.desde : ''))}
    ${hist ? fila(hist, 'Simulado ' + hist.desde.slice(0,4) + '–' + hist.hasta.slice(0,4)) : ''}
    ${!D.vivo ? '<tr><td colspan="8" class="muted">El marcador en vivo empieza cuando se publique la TRM de la primera sesión pronosticada.</td></tr>' : ''}
  </table><p class="muted">"Error" es la raíz del error cuadrático medio del cambio porcentual de la TRM; un cociente menor que 1 favorece a Ridge. "Sin cambio" supone que la TRM se queda igual. El período simulado reconstruye cómo habría pronosticado la herramienta con la información de cada día; solo el período en vivo es un registro real.</p>`;
}

// --- Gráfico 2: cociente móvil ---
function g2() {
  const g = D.g2, text = css('--text-secondary'), grid = css('--grid');
  if (!g.x.length) { document.getElementById('g2').innerHTML = '<p class="muted">Sin datos suficientes.</p>'; return; }
  const shapes = [{type:'line', xref:'paper', x0:0, x1:1, y0:1, y1:1, line:{color: text, width:1, dash:'dot'}}];
  const ann = [];
  if (g.inicio_vivo) {
    shapes.push({type:'line', x0:g.inicio_vivo, x1:g.inicio_vivo, yref:'paper', y0:0, y1:1, line:{color: text, width:1, dash:'dash'}});
    ann.push({x:g.inicio_vivo, yref:'paper', y:1, text:'inicio en vivo', showarrow:false, xanchor:'left', font:{color:text, size:11}});
  }
  Plotly.newPlot('g2', [{x:g.x, y:g.y, mode:'lines', line:{color: css('--series-1'), width:2},
      hovertemplate:'%{x|%d %b %Y}<br>Ridge / AR(1): %{y:.3f}<extra></extra>', showlegend:false}], {
    margin:{l:56, r:16, t:8, b:40}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
    font:{color: text, family:'system-ui'}, separators:',.', shapes, annotations: ann,
    xaxis:{gridcolor: grid, linecolor: grid}, yaxis:{gridcolor: grid, zeroline:false}
  }, CFG);
}

// --- Salud ---
function salud() {
  const a = D.estado.alertas || [];
  const etiquetas = {error:'ERROR', advertencia:'AVISO', info:'INFO'};
  let html = a.length ? a.map(x => `<div class="alert"><span class="badge b-${x.nivel}">${etiquetas[x.nivel] || x.nivel}</span><span>${x.msg}</span></div>`).join('')
                      : '<div class="alert"><span class="badge b-ok">OK</span><span>Sin alertas en la última ejecución.</span></div>';
  const s = D.estado.salud || {};
  const items = Object.entries(s).map(([k, v]) => `<tr><td>${k.replaceAll('_', ' ')}</td><td>${v}</td></tr>`).join('');
  html += `<p class="muted" style="margin-top:12px">Estado del pronóstico: ${D.estado.pronostico || '—'}</p>`;
  if (items) html += `<details><summary>Indicadores técnicos</summary><table>${items}</table>
     <p class="muted">La correlación de la foto de las 7:00 p.m. con el S&P 500 del mismo día debe ser claramente distinta de cero (negativa para USD/MXN). Si se acerca a cero, Yahoo pudo cambiar el horario de sus datos.</p></details>`;
  document.getElementById('salud').innerHTML = html;
}

// --- Selector de fechas propio, por niveles: años -> meses -> días ---
const MESES_C = ['ene','feb','mar','abr','may','jun','jul','ago','sep','oct','nov','dic'];
const ICONO_CAL = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/></svg>';
const isoAdmy = iso => { const [y, m, d] = iso.split('-'); return `${d}/${m}/${y}`; };
function dmyAIso(txt) {
  const m = txt.trim().match(/^(\d{1,2})[\/\-.](\d{1,2})[\/\-.](\d{4})$/);
  if (!m) return null;
  const [d, mo, y] = [+m[1], +m[2], +m[3]];
  const f = new Date(Date.UTC(y, mo - 1, d));
  if (f.getUTCFullYear() !== y || f.getUTCMonth() !== mo - 1 || f.getUTCDate() !== d) return null;
  return f.toISOString().slice(0, 10);
}
function SelectorFecha(boxId, etiqueta, alElegir) {
  const box = document.getElementById(boxId);
  box.innerHTML = `<input type="text" inputmode="numeric" placeholder="dd/mm/aaaa" aria-label="${etiqueta}"><button class="cal-btn" type="button" aria-label="Abrir calendario (${etiqueta})" aria-expanded="false">${ICONO_CAL}</button><div class="cal-pop" hidden role="dialog" aria-label="Calendario"></div>`;
  const input = box.querySelector('input'), btn = box.querySelector('.cal-btn'), pop = box.querySelector('.cal-pop');
  const S = {valor:null, min:null, max:null, nivel:'anios', anio:null, mes:null};
  const enRango = iso => iso >= S.min && iso <= S.max;
  const fin = (y, m) => new Date(Date.UTC(y, m + 1, 0)).getUTCDate();
  const iso = (y, m, d) => `${y}-${String(m + 1).padStart(2, '0')}-${String(d).padStart(2, '0')}`;
  function render() {
    const yMin = +S.min.slice(0, 4), yMax = +S.max.slice(0, 4);
    let nav = '', grid = '';
    if (S.nivel === 'anios') {
      nav = `<span class="cal-ruta">Elige un año</span>`;
      let b = '';
      for (let y = yMin; y <= yMax; y++) b += `<button data-y="${y}" class="${S.valor && +S.valor.slice(0,4) === y ? 'sel' : ''}">${y}</button>`;
      grid = `<div class="cal-grid c4">${b}</div>`;
    } else if (S.nivel === 'meses') {
      nav = `<button data-a="prev" ${S.anio <= yMin ? 'disabled' : ''} aria-label="Año anterior">‹</button>
             <span class="cal-ruta"><button data-a="anios" title="Ver todos los años">${S.anio}</button></span>
             <button data-a="next" ${S.anio >= yMax ? 'disabled' : ''} aria-label="Año siguiente">›</button>`;
      grid = '<div class="cal-grid c4">' + MESES_C.map((n, m) => {
        const dis = iso(S.anio, m, fin(S.anio, m)) < S.min || iso(S.anio, m, 1) > S.max;
        const sel = S.valor && S.valor.slice(0, 7) === iso(S.anio, m, 1).slice(0, 7);
        return `<button data-m="${m}" ${dis ? 'disabled' : ''} class="${sel ? 'sel' : ''}">${n}</button>`;
      }).join('') + '</div>';
    } else {
      const primero = iso(S.anio, S.mes, 1), ultimo = iso(S.anio, S.mes, fin(S.anio, S.mes));
      nav = `<button data-a="prev" ${primero <= S.min ? 'disabled' : ''} aria-label="Mes anterior">‹</button>
             <span class="cal-ruta"><button data-a="anios" title="Ver todos los años">${S.anio}</button> › <button data-a="meses" title="Ver los meses de ${S.anio}">${MESES_C[S.mes]}</button></span>
             <button data-a="next" ${ultimo >= S.max ? 'disabled' : ''} aria-label="Mes siguiente">›</button>`;
      const off = (new Date(Date.UTC(S.anio, S.mes, 1)).getUTCDay() + 6) % 7;   // semana desde el lunes
      let b = ['lu','ma','mi','ju','vi','sá','do'].map(d => `<span class="dsem">${d}</span>`).join('') + '<span></span>'.repeat(off);
      for (let d = 1; d <= fin(S.anio, S.mes); d++) {
        const f = iso(S.anio, S.mes, d);
        b += `<button data-d="${d}" ${enRango(f) ? '' : 'disabled'} class="${S.valor === f ? 'sel' : ''}">${d}</button>`;
      }
      grid = `<div class="cal-grid c7">${b}</div>`;
    }
    pop.innerHTML = `<div class="cal-nav">${nav}</div>${grid}`;
  }
  function abrir() {
    const v = S.valor || S.max;
    S.anio = +v.slice(0, 4); S.mes = +v.slice(5, 7) - 1; S.nivel = 'dias';
    render(); pop.hidden = false; btn.setAttribute('aria-expanded', 'true');
  }
  function cerrar() { pop.hidden = true; btn.setAttribute('aria-expanded', 'false'); }
  btn.addEventListener('click', e => { e.stopPropagation(); pop.hidden ? abrir() : cerrar(); });
  pop.addEventListener('click', e => {
    e.stopPropagation();
    const b = e.target.closest('button'); if (!b || b.disabled) return;
    if (b.dataset.y) { S.anio = +b.dataset.y; S.nivel = 'meses'; }
    else if (b.dataset.m) { S.mes = +b.dataset.m; S.nivel = 'dias'; }
    else if (b.dataset.d) { const f = iso(S.anio, S.mes, +b.dataset.d); cerrar(); alElegir(f); return; }
    else if (b.dataset.a === 'anios') S.nivel = 'anios';
    else if (b.dataset.a === 'meses') S.nivel = 'meses';
    else if (b.dataset.a === 'prev' || b.dataset.a === 'next') {
      const k = b.dataset.a === 'prev' ? -1 : 1;
      if (S.nivel === 'meses') S.anio += k;
      else { S.mes += k; if (S.mes < 0) { S.mes = 11; S.anio--; } if (S.mes > 11) { S.mes = 0; S.anio++; } }
    }
    render();
  });
  document.addEventListener('click', e => { if (!box.contains(e.target)) cerrar(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') cerrar(); });
  const confirmarTexto = () => {
    const f = dmyAIso(input.value);
    if (!f) { input.classList.add('invalida'); return; }
    input.classList.remove('invalida'); alElegir(f);
  };
  input.addEventListener('change', confirmarTexto);
  input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); confirmarTexto(); } });
  return {
    set(v) { S.valor = v; input.value = isoAdmy(v); input.classList.remove('invalida'); },
    rango(a, b) { S.min = a; S.max = b; },
    get valor() { return S.valor; }
  };
}

// --- Gráfico 3: historia completa ---
const H = {datos:null, tipo:'nominal', x:[], desde:null, hasta:null};
const BANDA = ['1994-01-01', '1999-09-24'];
const fmtF = d => d.toISOString().slice(0, 10);
const fechaLarga = s => { const [y, m, d] = s.split('-'); return `${+d} ${['ene','feb','mar','abr','may','jun','jul','ago','sep','oct','nov','dic'][+m-1]} ${y}`; };
const mesLargo = s => { const [y, m] = s.split('-'); return ['enero','febrero','marzo','abril','mayo','junio','julio','agosto','septiembre','octubre','noviembre','diciembre'][+m-1] + ' de ' + y; };
function serieH() { const h = H.datos; return H.tipo === 'real' ? h.trm.map((v, i) => v * h.factor_real[i]) : h.trm; }
function resumenH() {
  const y = serieH(), i0 = Math.max(0, H.x.findIndex(d => d >= H.desde)), i1 = (() => { let j = H.x.length - 1; while (j > 0 && H.x[j] > H.hasta) j--; return j; })();
  if (i1 < i0) { document.getElementById('h_resumen').innerHTML = ''; return; }
  let mn = i0, mx = i0;
  for (let i = i0; i <= i1; i++) { if (y[i] < y[mn]) mn = i; if (y[i] > y[mx]) mx = i; }
  const ch = y[i1] - y[i0], pc = ch / y[i0];
  const caja = (k, v, f='') => `<div><div class="k">${k}</div><div class="v">${v}</div><div class="f">${f}</div></div>`;
  document.getElementById('h_resumen').innerHTML =
    caja('Inicio', '$' + num(y[i0]), fechaLarga(H.x[i0])) + caja('Final', '$' + num(y[i1]), fechaLarga(H.x[i1])) +
    caja('Cambio', (ch >= 0 ? '+' : '−') + '$' + num(Math.abs(ch)), (pc >= 0 ? '+' : '−') + pct(Math.abs(pc), 1)) +
    caja('Mínimo', '$' + num(y[mn]), fechaLarga(H.x[mn])) + caja('Máximo', '$' + num(y[mx]), fechaLarga(H.x[mx]));
}
function dibujarH() {
  const text = css('--text-secondary'), grid = css('--grid'), real = H.tipo === 'real';
  const nombre = real ? `TRM ajustada por inflación (pesos de ${mesLargo(H.datos.ipc_hasta)})` : 'TRM nominal';
  const tr = {x: H.x, y: serieH(), type:'scatter', mode:'lines', name: nombre, line:{color: css('--series-1'), width:1.5},
              hovertemplate: '%{x|%d %b %Y}<br>' + (real ? 'Ajustada: ' : 'TRM: ') + '$%{y:,.2f}<extra></extra>', showlegend:false};
  const shapes = [{type:'rect', xref:'x', yref:'paper', x0:BANDA[0], x1:BANDA[1], y0:0, y1:1, fillcolor: grid, opacity:0.6, line:{width:0}, layer:'below'}];
  const ann = [{x:'1996-11-01', yref:'paper', y:0.98, text:'Banda cambiaria', showarrow:false, font:{color:text, size:11}}];
  Plotly.react('g3', [tr], {
    margin:{l:64, r:16, t:8, b:40}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
    font:{color:text, family:'system-ui'}, separators:',.', hovermode:'x', spikedistance:-1, shapes, annotations: ann,
    xaxis:{...GUIA(), gridcolor:grid, linecolor:grid, range:[H.desde, H.hasta], rangeslider:{visible:true, thickness:0.08, bgcolor:'rgba(0,0,0,0)', bordercolor:grid}},
    yaxis:{...GUIA(), gridcolor:grid, tickprefix:'$', tickformat:',.0f', type: document.getElementById('h_log').checked ? 'log' : 'linear', autorange:true, fixedrange:false}
  }, CFG);
  ajustarY();
  document.getElementById('h_nota').innerHTML = real
    ? `Ajustada por inflación: TRM × (IPC de EE. UU. / IPC de Colombia), expresada en pesos de ${mesLargo(H.datos.ipc_hasta)} (en ese mes coincide con la nominal). Fuente del IPC: OCDE, mensual, interpolado por día. Después de ${mesLargo(H.datos.ipc_hasta)} se usa el último IPC disponible. El IPC de EE. UU. de octubre de 2025 no existe (cierre del gobierno federal) y se interpola. Mide cuánto se encareció el dólar más allá de la diferencia de inflación entre ambos países.`
    : `TRM oficial vigente cada día (los fines de semana y festivos repite el valor anterior). Sombreado: régimen de banda cambiaria (enero de 1994 a septiembre de 1999); antes y durante ese período el comportamiento no es comparable con la flotación libre. Valores nominales: no descuentan la inflación.`;
}
const DET = {rango:'3M'};
function dibujarDetalle() {
  const max = H.x[H.x.length - 1], fin = new Date(max + 'T00:00:00Z'), ini = new Date(fin);
  if (DET.rango === '1M') ini.setUTCMonth(ini.getUTCMonth() - 1);
  else if (DET.rango === '3M') ini.setUTCMonth(ini.getUTCMonth() - 3);
  else ini.setUTCMonth(0, 1);
  const desde = fmtF(ini), y = serieH(), real = H.tipo === 'real';
  const i0 = H.x.findIndex(d => d >= desde), xs = H.x.slice(i0), ys = y.slice(i0);
  const lo = Math.min(...ys), hi = Math.max(...ys), pad = (hi - lo) * 0.08 + 1;
  const text = css('--text-secondary'), grid = css('--grid');
  Plotly.react('g4', [{x: xs, y: ys, type:'scatter', mode:'lines+markers', line:{color: css('--series-1'), width:2},
      marker:{size:4, color: css('--series-1')}, showlegend:false,
      hovertemplate: '%{x|%d %b %Y}<br>' + (real ? 'Ajustada: ' : 'TRM: ') + '$%{y:,.2f}<extra></extra>'}], {
    margin:{l:64, r:16, t:8, b:36}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
    font:{color:text, family:'system-ui'}, separators:',.', hovermode:'x', spikedistance:-1,
    xaxis:{...GUIA(), gridcolor:grid, linecolor:grid},
    yaxis:{...GUIA(), gridcolor:grid, tickprefix:'$', tickformat:',.0f', range:[lo - pad, hi + pad]}
  }, CFG);
  const ch = ys[ys.length - 1] - ys[0], pc = ch / ys[0];
  document.getElementById('d_resumen').textContent =
    `Último dato: $${num(ys[ys.length - 1])} (${fechaLarga(xs[xs.length - 1])}) · cambio en la ventana: ${ch >= 0 ? '+' : '−'}$${num(Math.abs(ch))} (${pc >= 0 ? '+' : '−'}${pct(Math.abs(pc), 1)})`;
}
function ajustarY() {   // el eje vertical se ajusta a la ventana elegida
  const y = serieH(); let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < H.x.length; i++) if (H.x[i] >= H.desde && H.x[i] <= H.hasta) { lo = Math.min(lo, y[i]); hi = Math.max(hi, y[i]); }
  if (!isFinite(lo)) return;
  const log = document.getElementById('h_log').checked;
  const r = log ? [Math.log10(lo) - 0.01, Math.log10(hi) + 0.01] : [lo - (hi - lo) * 0.05 - 1, hi + (hi - lo) * 0.05 + 1];
  Plotly.relayout('g3', {'yaxis.range': r, 'yaxis.autorange': false});
}
function marcarBoton(r) {
  document.querySelectorAll('#h_botones button').forEach(b => b.setAttribute('aria-pressed', b.dataset.r === r ? 'true' : 'false'));
}
function fijarVentana(d, h, redibujar=true, boton=null) {
  const min = H.x[0], max = H.x[H.x.length - 1];
  H.desde = d < min ? min : (d > max ? max : d); H.hasta = h > max ? max : (h < min ? min : h);
  if (H.hasta < H.desde) [H.desde, H.hasta] = [H.hasta, H.desde];
  H.selDesde.set(H.desde); H.selHasta.set(H.hasta);
  marcarBoton(boton);   // un cambio manual (fechas o arrastre) desmarca el botón
  resumenH();
  if (redibujar) { Plotly.relayout('g3', {'xaxis.range': [H.desde, H.hasta]}); ajustarY(); }
}
async function iniciarH() {
  try { H.datos = await (await fetch('trm_historica.json', {cache:'no-cache'})).json(); }
  catch (e) { document.getElementById('g3').innerHTML = '<p class="muted">No se pudo cargar la historia de la TRM.</p>'; return; }
  const t0 = new Date(H.datos.inicio + 'T00:00:00Z');
  H.x = H.datos.trm.map((_, i) => fmtF(new Date(t0.getTime() + i * 86400000)));
  const max = H.x[H.x.length - 1];
  H.selDesde = SelectorFecha('h_desde_box', 'Fecha desde', f => fijarVentana(f, H.hasta));
  H.selHasta = SelectorFecha('h_hasta_box', 'Fecha hasta', f => fijarVentana(H.desde, f));
  H.selDesde.rango(H.x[0], max); H.selHasta.rango(H.x[0], max);
  if (!H.datos.factor_real) { const b = document.getElementById('h_real_btn'); b.disabled = true; b.title = 'Aún no hay datos de IPC'; }
  H.desde = H.x[0]; H.hasta = max;
  dibujarH(); fijarVentana(H.x[0], max, false, 'todo');
  document.querySelectorAll('#h_botones button').forEach(b => b.addEventListener('click', () => {
    const fin = new Date(max + 'T00:00:00Z'), r = b.dataset.r, ini = new Date(fin);
    if (r === '1M') ini.setUTCMonth(ini.getUTCMonth() - 1); else if (r === '6M') ini.setUTCMonth(ini.getUTCMonth() - 6);
    else if (r === '1A') ini.setUTCFullYear(ini.getUTCFullYear() - 1); else if (r === '5A') ini.setUTCFullYear(ini.getUTCFullYear() - 5);
    else if (r === '10A') ini.setUTCFullYear(ini.getUTCFullYear() - 10);
    fijarVentana(r === 'todo' ? H.x[0] : (r === '2000' ? '2000-01-01' : fmtF(ini)), max, true, r);
  }));
  document.querySelectorAll('#h_tipo button').forEach(b => b.addEventListener('click', () => {
    if (b.disabled) return; H.tipo = b.dataset.t;
    document.querySelectorAll('#h_tipo button').forEach(x => x.setAttribute('aria-pressed', x === b));
    dibujarH(); resumenH(); dibujarDetalle();
  }));
  document.querySelectorAll('#d_rango button').forEach(b => b.addEventListener('click', () => {
    DET.rango = b.dataset.d;
    document.querySelectorAll('#d_rango button').forEach(x => x.setAttribute('aria-pressed', x === b));
    dibujarDetalle();
  }));
  dibujarDetalle();
  document.getElementById('h_log').addEventListener('change', () => { dibujarH(); });
  document.getElementById('g3').on('plotly_relayout', ev => {   // arrastre en la gráfica o en la barra deslizante
    const a = ev['xaxis.range[0]'] || (ev['xaxis.range'] && ev['xaxis.range'][0]);
    const z = ev['xaxis.range[1]'] || (ev['xaxis.range'] && ev['xaxis.range'][1]);
    if (a && z) {
      const da = String(a).slice(0, 10), dz = String(z).slice(0, 10);
      if (da === H.desde && dz === H.hasta) return;   // aviso de un cambio hecho por la propia página
      fijarVentana(da, dz, false); ajustarY();
    }
    else if (ev['xaxis.autorange']) { fijarVentana(H.x[0], max, false); ajustarY(); }
  });
  document.getElementById('h_csv').addEventListener('click', () => {
    const y = serieH(), filas = ['fecha,' + (H.tipo === 'real' ? 'trm_ajustada_inflacion' : 'trm_nominal')];
    H.x.forEach((d, i) => { if (d >= H.desde && d <= H.hasta) filas.push(d + ',' + y[i].toFixed(2)); });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([filas.join('\n')], {type:'text/csv'}));
    a.download = `trm_${H.tipo}_${H.desde}_${H.hasta}.csv`; a.click();
  });
}

g1(); marcador(); g2(); salud(); iniciarH();
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { g1(); g2(); if (H.datos) { dibujarH(); dibujarDetalle(); } });
</script>
</body>
</html>
""".replace("__VENTANA__", str(VENTANA_MARCADOR))
