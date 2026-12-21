"""Almacenamiento en CSV que SOLO AGREGA: los valores ya guardados no se sobrescriben. Si una fuente
publica un valor distinto para una fecha ya guardada, se registra como revisión (alerta)."""
import pandas as pd


def leer(path, parse_index=True):
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col=0)
    if parse_index:
        df.index = pd.to_datetime(df.index)
    return df


def agregar(path, nuevo, tol=1e-6):
    """Agrega filas (fechas) nuevas y valores nuevos en celdas vacías. Devuelve (df, revisiones)."""
    viejo = leer(path)
    nuevo = nuevo.copy()
    nuevo.index = pd.to_datetime(nuevo.index)
    if viejo.empty:
        out, revisiones = nuevo.sort_index(), []
    else:
        cols = list(dict.fromkeys(list(viejo.columns) + list(nuevo.columns)))
        viejo = viejo.reindex(columns=cols)
        comun = viejo.index.intersection(nuevo.index)
        revisiones = []
        for c in nuevo.columns:
            a, b = viejo.loc[comun, c], nuevo.loc[comun, c]
            num_a, num_b = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
            diff = (num_a - num_b).abs() > tol * num_a.abs().clip(lower=1)
            for d in comun[(a.notna() & b.notna() & diff).values]:
                revisiones.append({"fecha": d.date().isoformat(), "columna": c,
                                   "guardado": a.loc[d], "fuente": b.loc[d]})
        out = viejo.combine_first(nuevo.reindex(columns=cols))   # lo guardado tiene prioridad
        out = out.sort_index()
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path)
    return out, revisiones
