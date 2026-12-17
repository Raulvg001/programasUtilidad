"""Preparación de datos para modelos: detectar el tipo de problema, dividir y preprocesar."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def tipo_problema(y: pd.Series, max_clases: int = 20) -> str:
    """
    'clasificacion' si y es texto/bool/categoría o numérica con pocos valores distintos,
    'regresion' en otro caso.
    """
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "clasificacion"
    if pd.api.types.is_integer_dtype(y) and y.nunique() <= max_clases:
        return "clasificacion"
    return "regresion"


def dividir(df: pd.DataFrame, objetivo: str, test_size: float = 0.2,
            estratificar: bool | None = None, random_state: int = 42):
    """
    Separa X / y y hace train/test.
    estratificar=None -> estratifica automáticamente si es clasificación
    (mantiene la proporción de clases en train y test).
    Devuelve X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[objetivo])
    y = df[objetivo]
    if estratificar is None:
        estratificar = tipo_problema(y) == "clasificacion"
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y if estratificar else None,
    )


def crear_preprocesador(X: pd.DataFrame, escalar: bool = True, max_categorias: int = 50) -> ColumnTransformer:
    """
    ColumnTransformer que se adapta a las columnas de X:
      numéricas   -> rellena nulos con la mediana (+ StandardScaler si escalar=True)
      categóricas -> rellena nulos con la moda + OneHotEncoder
    Las categorías que salgan en test y no estuvieran en train se ignoran (no rompe).
    max_categorias: agrupa las categorías poco frecuentes si una columna tiene demasiadas.
    """
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()

    pasos_num = [("imputar", SimpleImputer(strategy="median"))]
    if escalar:
        pasos_num.append(("escalar", StandardScaler()))

    pasos_cat = [
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 max_categories=max_categorias, sparse_output=False)),
    ]

    return ColumnTransformer(
        [("num", Pipeline(pasos_num), num), ("cat", Pipeline(pasos_cat), cat)],
        remainder="drop",
        verbose_feature_names_out=False,
    )