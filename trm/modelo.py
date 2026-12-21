"""Modelo de pronóstico (Ridge y AR(1)) e intervalos (AR(1)-GARCH-t + conformal por régimen).
Implementa exactamente el sistema evaluado en el Paso 3 enmendado y en la evaluación final."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from .config import FEATURES

RIDGE_GRID = np.logspace(-2, 4, 25)


# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
def construir_variables(ds):
    """ds: spot por sesión y columnas X_* (información con fecha real < sesión).
    Devuelve r (objetivo, en %) y F (variables, todas conocibles antes de la sesión)."""
    spot = ds["spot"]
    r = (100 * np.log(spot).diff()).rename("r")
    F = pd.DataFrame(index=ds.index)
    for k in range(1, 6):
        F[f"r_lag{k}"] = r.shift(k)
    F["vol20"] = r.shift(1).rolling(20).std()
    F["dias_desde_sesion_previa"] = ds.index.to_series().diff().dt.days
    for d in range(1, 5):
        F[f"dow_{d}"] = (ds.index.dayofweek == d).astype(float)
    for c in ["wti", "usdclp", "dxy", "usdmxn", "usdbrl"]:
        F[f"ret_{c}"] = 100 * np.log(ds[f"X_{c}"]).diff()
    F["d_ust10"] = ds["X_ust10"].diff()
    F["log_vix"] = np.log(ds["X_vix"])
    F["d_log_vix"] = F["log_vix"].diff()
    return r, F[FEATURES]


# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
class PrepT(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanquantile(X, 0.005, axis=0), np.nanquantile(X, 0.995, axis=0)
        Xc = np.clip(X, self.lo_, self.hi_)
        self.mu_, self.sd_ = Xc.mean(axis=0), Xc.std(axis=0)
        self.sd_[self.sd_ == 0] = 1
        return self

    def transform(self, X):
        return (np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_) - self.mu_) / self.sd_


def ajustar_ridge(y, X):
    pipe = Pipeline([("prep", PrepT()), ("m", Ridge())])
    gs = GridSearchCV(pipe, {"m__alpha": RIDGE_GRID}, cv=TimeSeriesSplit(n_splits=5, gap=5),
                      scoring="neg_mean_squared_error", n_jobs=1)
    return gs.fit(X.values, y.values)


def ajustar_ar1(y, X):
    Z = np.column_stack([np.ones(len(X)), X["r_lag1"].values])
    coef, *_ = np.linalg.lstsq(Z, y.values, rcond=None)
    return coef


# ---------------------------------------------------------------------------
# Volatilidad: AR(1)-GARCH(1,1)-t
# ---------------------------------------------------------------------------
def sigma_garch(r_hist, est_window=2500, params=None):
    """Volatilidad a un paso del error de un AR(1) para la sesión siguiente al último dato de r_hist.
    Si no se dan parámetros, se estiman con las últimas `est_window` sesiones."""
    from arch import arch_model

    hist = r_hist.dropna().iloc[-est_window:]
    if params is None:
        params = arch_model(hist, mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t",
                            rescale=False).fit(disp="off").params
    c, phi = params["Const"], params["r[1]"]
    om, al, be, nu = params["omega"], params["alpha[1]"], params["beta[1]"], params["nu"]
    h = hist.values[-501:]
    e = h[1:] - c - phi * h[:-1]
    s2 = e.var()
    for x in e:
        s2 = om + al * x**2 + be * s2
    return float(np.sqrt(s2)), float(nu), params


# ---------------------------------------------------------------------------
# Intervalos conformales por régimen (Mondrian)
# ---------------------------------------------------------------------------
def cuantiles_mondrian(sigma_t, nu_t, hist_sigma, hist_score, levels=(0.80, 0.95), window=500, min_group=100):
    """Cuantil de |e|/sigma para la sesión objetivo, calibrado con las sesiones pasadas del mismo
    tercil de volatilidad. hist_sigma/hist_score: historia (orden cronológico) de sigmas pronosticadas
    y puntajes realizados. Los terciles de cada sesión pasada se recalculan como se habrían calculado
    en su momento (cortes de las `window` sigmas anteriores)."""
    hs, sc = np.asarray(hist_sigma, float), np.asarray(hist_score, float)
    groups = np.ones(len(hs), dtype=int)
    for i in range(len(hs)):
        past = hs[max(0, i - window):i]
        if len(past) >= 60:
            c1, c2 = np.quantile(past, [1 / 3, 2 / 3])
            groups[i] = 0 if hs[i] <= c1 else (1 if hs[i] <= c2 else 2)
    past = hs[-window:]
    if len(past) >= 60:
        c1, c2 = np.quantile(past, [1 / 3, 2 / 3])
        g = 0 if sigma_t <= c1 else (1 if sigma_t <= c2 else 2)
    else:
        g = 1
    mine = sc[groups == g][-window:]
    out = {}
    for lv in levels:
        if len(mine) >= min_group:
            n = len(mine)
            q = float(np.quantile(mine, min(np.ceil((n + 1) * lv) / n, 1.0)))
        else:
            q = float(stats.t.ppf(0.5 + lv / 2, nu_t) * np.sqrt((nu_t - 2) / nu_t))
        out[lv] = q
    return out, ["baja", "media", "alta"][g]
