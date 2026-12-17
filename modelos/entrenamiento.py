"""Entrenar, comparar con validación cruzada y optimizar hiperparámetros."""

import time

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from .catalogo import obtener_grid, obtener_modelos
from .preprocesado import crear_preprocesador, tipo_problema

# Métrica principal por defecto (la que se usa para ordenar y optimizar)
SCORING_DEFECTO = {"clasificacion": "f1_weighted", "regresion": "neg_root_mean_squared_error"}

# Métricas que se calculan al comparar modelos
METRICAS_CV = {
    "clasificacion": ["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"],
    "regresion": ["r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"],
}


def _resolver_modelo(modelo: str | BaseEstimator, tipo: str, random_state: int) -> BaseEstimator:
    """Acepta el nombre del catálogo ('random_forest') o un estimador ya creado."""
    if isinstance(modelo, str):
        return obtener_modelos(tipo, random_state)[modelo]
    return clone(modelo)


def _cv(tipo: str, cv: int, random_state: int):
    if tipo == "clasificacion":
        return StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    return KFold(n_splits=cv, shuffle=True, random_state=random_state)


def crear_pipeline(modelo: BaseEstimator, X: pd.DataFrame, escalar: bool = True) -> Pipeline:
    """Pipeline = preprocesador adaptado a X + modelo. Se entrena y predice como un modelo normal."""
    return Pipeline([("prep", crear_preprocesador(X, escalar=escalar)), ("modelo", modelo)])


def entrenar(modelo: str | BaseEstimator, X: pd.DataFrame, y: pd.Series, tipo: str | None = None,
             random_state: int = 42, **params) -> Pipeline:
    """
    Entrena un modelo (por nombre del catálogo o estimador propio) con su preprocesado.
    **params se aplican al modelo: entrenar("random_forest", X, y, n_estimators=500)
    """
    tipo = tipo or tipo_problema(y)
    est = _resolver_modelo(modelo, tipo, random_state)
    if params:
        est.set_params(**params)
    pipe = crear_pipeline(est, X)
    pipe.fit(X, y)
    return pipe


def comparar_modelos(X: pd.DataFrame, y: pd.Series, tipo: str | None = None,
                     modelos: list[str] | dict | None = None, cv: int = 5,
                     random_state: int = 42, verbose: bool = True) -> pd.DataFrame:
    """
    Validación cruzada de varios modelos con las mismas particiones.
    modelos: None = todos los del catálogo | lista de nombres | dict {nombre: estimador}
    Devuelve una tabla ordenada de mejor a peor por la métrica principal.
    (En regresión los errores salen en positivo: MAE y RMSE, menor = mejor.)
    """
    tipo = tipo or tipo_problema(y)
    catalogo = obtener_modelos(tipo, random_state)
    if modelos is None:
        modelos = catalogo
    elif isinstance(modelos, list):
        modelos = {n: catalogo[n] for n in modelos}

    splitter = _cv(tipo, cv, random_state)
    filas = []
    for nombre, est in modelos.items():
        inicio = time.perf_counter()
        res = cross_validate(crear_pipeline(clone(est), X), X, y, cv=splitter,
                             scoring=METRICAS_CV[tipo], n_jobs=-1)
        fila = {"modelo": nombre}
        for m in METRICAS_CV[tipo]:
            valores = res[f"test_{m}"]
            nombre_m = m.replace("neg_", "").replace("root_mean_squared_error", "rmse").replace("mean_absolute_error", "mae")
            signo = -1 if m.startswith("neg_") else 1
            fila[nombre_m] = signo * valores.mean()
            fila[f"{nombre_m}_std"] = valores.std()
        fila["segundos"] = time.perf_counter() - inicio
        filas.append(fila)
        if verbose:
            print(f"  {nombre:16} {fila['segundos']:6.1f}s")

    tabla = pd.DataFrame(filas).set_index("modelo")
    orden = "f1_weighted" if tipo == "clasificacion" else "rmse"
    return tabla.sort_values(orden, ascending=(tipo == "regresion")).round(4)


def optimizar(modelo: str, X: pd.DataFrame, y: pd.Series, tipo: str | None = None,
              grid: dict | None = None, n_iter: int = 30, cv: int = 5, scoring: str | None = None,
              random_state: int = 42, verbose: bool = True) -> RandomizedSearchCV:
    """
    Búsqueda aleatoria de hiperparámetros (más rápida que GridSearch y casi igual de buena).
    Usa la rejilla del catálogo si no se pasa 'grid'.
    Devuelve el buscador entrenado:
        busqueda.best_estimator_  -> pipeline final ya reentrenado con todo X
        busqueda.best_params_     -> mejores hiperparámetros
        busqueda.best_score_      -> puntuación media en CV
    """
    tipo = tipo or tipo_problema(y)
    grid = obtener_grid(tipo, modelo) if grid is None else grid
    pipe = crear_pipeline(_resolver_modelo(modelo, tipo, random_state), X)
    scoring = scoring or SCORING_DEFECTO[tipo]

    busqueda = RandomizedSearchCV(
        pipe, grid, n_iter=n_iter if grid else 1, cv=_cv(tipo, cv, random_state),
        scoring=scoring, n_jobs=-1, random_state=random_state, refit=True,
    )
    busqueda.fit(X, y)

    if verbose:
        # las métricas de error vienen en negativo ('neg_...'): se muestran en positivo
        valor = -busqueda.best_score_ if scoring.startswith("neg_") else busqueda.best_score_
        print(f"Mejor {scoring.removeprefix('neg_')}: {valor:.4f}")
        for k, v in busqueda.best_params_.items():
            print(f"  {k.replace('modelo__', '')}: {v}")
    return busqueda