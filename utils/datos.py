"""Utilidades de pandas: carga/guardado, resumen, limpieza, nulos, outliers y memoria."""

from pathlib import Path

import numpy as np
import pandas as pd

from .texto import a_snake_case

RutaLike = str | Path


# ---------------------------------------------------------------------------
# Carga y guardado
# ---------------------------------------------------------------------------

def cargar(ruta: RutaLike, **kwargs) -> pd.DataFrame:
    """
    Carga csv/txt/xlsx/xls/parquet/json/pkl según la extensión.
    En CSV detecta el separador y prueba utf-8 y luego latin-1.
    Para CSV grandes conviene indicar sep="," (la detección automática es más lenta).
    """
    ruta = Path(ruta)
    ext = ruta.suffix.lower()

    if ext in (".csv", ".txt"):
        if "sep" not in kwargs:
            kwargs.update(sep=None, engine="python")
        if "encoding" in kwargs:
            return pd.read_csv(ruta, **kwargs)
        for enc in ("utf-8-sig", "latin-1"):
            try:
                return pd.read_csv(ruta, encoding=enc, **kwargs)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"No se pudo leer {ruta} con utf-8 ni latin-1")
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(ruta, **kwargs)
    if ext == ".parquet":
        return pd.read_parquet(ruta, **kwargs)
    if ext == ".json":
        return pd.read_json(ruta, **kwargs)
    if ext == ".pkl":
        return pd.read_pickle(ruta, **kwargs)
    raise ValueError(f"Extensión no soportada: {ext}")


def guardar(df: pd.DataFrame, ruta: RutaLike, **kwargs) -> Path:
    """Guarda según la extensión. Crea las carpetas y no escribe el índice en csv/xlsx."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ext = ruta.suffix.lower()

    if ext == ".csv":
        kwargs.setdefault("index", False)
        kwargs.setdefault("encoding", "utf-8-sig")  # para que Excel lea bien las tildes
        df.to_csv(ruta, **kwargs)
    elif ext == ".xlsx":
        kwargs.setdefault("index", False)
        df.to_excel(ruta, **kwargs)
    elif ext == ".parquet":
        df.to_parquet(ruta, **kwargs)
    elif ext == ".json":
        kwargs.setdefault("orient", "records")
        kwargs.setdefault("force_ascii", False)
        df.to_json(ruta, **kwargs)
    elif ext == ".pkl":
        df.to_pickle(ruta, **kwargs)
    else:
        raise ValueError(f"Extensión no soportada: {ext}")
    return ruta


# ---------------------------------------------------------------------------
# Exploración
# ---------------------------------------------------------------------------

def info_rapida(df: pd.DataFrame) -> None:
    """Muestra filas, columnas, memoria, duplicados y nulos."""
    mem = df.memory_usage(deep=True).sum() / 1024**2
    print(f"Filas: {len(df):,} | Columnas: {df.shape[1]} | Memoria: {mem:.2f} MB")
    print(f"Filas duplicadas: {df.duplicated().sum():,}")
    print(f"Celdas nulas: {df.isna().sum().sum():,} ({df.isna().mean().mean() * 100:.2f}%)")


def resumen(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por columna con tipo, nulos, % de nulos, valores únicos y un ejemplo."""
    return pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "nulos": df.isna().sum(),
        "%nulos": (df.isna().mean() * 100).round(2),
        "unicos": df.nunique(),
        "ejemplo": [df[c].dropna().iloc[0] if df[c].notna().any() else None for c in df.columns],
    })


def nulos(df: pd.DataFrame, solo_con_nulos: bool = True) -> pd.DataFrame:
    """Recuento y % de nulos por columna, de mayor a menor."""
    tabla = pd.DataFrame({
        "nulos": df.isna().sum(),
        "%nulos": (df.isna().mean() * 100).round(2),
    }).sort_values("nulos", ascending=False)
    return tabla[tabla["nulos"] > 0] if solo_con_nulos else tabla


def columnas_numericas(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()


def columnas_categoricas(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()


def frecuencias(serie: pd.Series, top: int = 10) -> pd.DataFrame:
    """value_counts con porcentaje (los nulos también cuentan)."""
    vc = serie.value_counts(dropna=False)
    return pd.DataFrame({"n": vc, "%": (vc / len(serie) * 100).round(2)}).head(top)


# ---------------------------------------------------------------------------
# Limpieza
# ---------------------------------------------------------------------------

def limpiar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """Pasa los nombres de columna a snake_case sin tildes: 'Fecha de Alta' -> 'fecha_de_alta'."""
    df = df.copy()
    df.columns = [a_snake_case(str(c)) for c in df.columns]
    return df


def eliminar_duplicados(df: pd.DataFrame, subset: list[str] | None = None, verbose: bool = True) -> pd.DataFrame:
    antes = len(df)
    df = df.drop_duplicates(subset=subset).reset_index(drop=True)
    if verbose:
        print(f"Duplicados eliminados: {antes - len(df):,}")
    return df


def numero_es(serie: pd.Series) -> pd.Series:
    """Convierte textos con formato español ('1.234,56 €') a float. Lo que no se pueda convertir queda en NaN."""
    s = (serie.astype(str)
         .str.replace(r"[^\d,.\-]", "", regex=True)
         .str.replace(".", "", regex=False)
         .str.replace(",", ".", regex=False))
    return pd.to_numeric(s, errors="coerce")


def rellenar_nulos(df: pd.DataFrame, num: str = "median", cat: str = "moda") -> pd.DataFrame:
    """
    Rellena los nulos así:
      numéricas -> 'median' | 'mean' | 0
      categóricas -> 'moda' | cualquier otro valor (ej. 'desconocido')
    """
    df = df.copy()
    for c in columnas_numericas(df):
        valor = df[c].median() if num == "median" else df[c].mean() if num == "mean" else num
        df[c] = df[c].fillna(valor)
    for c in columnas_categoricas(df):
        if cat == "moda":
            moda = df[c].mode()
            if not moda.empty:
                df[c] = df[c].fillna(moda.iloc[0])
        else:
            df[c] = df[c].fillna(cat)
    return df


def eliminar_columnas_nulas(df: pd.DataFrame, umbral: float = 0.5, verbose: bool = True) -> pd.DataFrame:
    """Quita las columnas con más de 'umbral' (0-1) de nulos."""
    quitar = df.columns[df.isna().mean() > umbral].tolist()
    if verbose and quitar:
        print(f"Columnas eliminadas (> {umbral:.0%} nulos): {quitar}")
    return df.drop(columns=quitar)


# ---------------------------------------------------------------------------
# Outliers
# ---------------------------------------------------------------------------

def outliers_iqr(serie: pd.Series, k: float = 1.5) -> pd.Series:
    """Máscara booleana: True si el valor queda fuera de [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (serie < q1 - k * iqr) | (serie > q3 + k * iqr)


def outliers_zscore(serie: pd.Series, umbral: float = 3.0) -> pd.Series:
    """Máscara booleana: True si el valor absoluto del z-score supera el umbral."""
    z = (serie - serie.mean()) / serie.std()
    return z.abs() > umbral


def resumen_outliers(df: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Cuántos outliers (IQR) tiene cada columna numérica."""
    filas = {c: outliers_iqr(df[c], k).sum() for c in columnas_numericas(df)}
    tabla = pd.DataFrame({"outliers": pd.Series(filas)})
    tabla["%"] = (tabla["outliers"] / len(df) * 100).round(2)
    return tabla.sort_values("outliers", ascending=False)


# ---------------------------------------------------------------------------
# Memoria
# ---------------------------------------------------------------------------

def optimizar_memoria(df: pd.DataFrame, umbral_categoria: float = 0.5, verbose: bool = True) -> pd.DataFrame:
    """
    Reduce los tipos numéricos al mínimo posible (int64 -> int8...) y convierte a 'category'
    las columnas de texto con pocos valores distintos (únicos/filas < umbral_categoria).
    """
    df = df.copy()
    antes = df.memory_usage(deep=True).sum() / 1024**2

    for c in df.select_dtypes(include="integer").columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    for c in df.select_dtypes(include="float").columns:
        df[c] = pd.to_numeric(df[c], downcast="float")
    for c in df.select_dtypes(include=["object", "string"]).columns:
        if len(df) and df[c].nunique() / len(df) < umbral_categoria:
            df[c] = df[c].astype("category")

    if verbose:
        despues = df.memory_usage(deep=True).sum() / 1024**2
        print(f"Memoria: {antes:.2f} MB -> {despues:.2f} MB ({(1 - despues / antes) * 100:.1f}% menos)")
    return df