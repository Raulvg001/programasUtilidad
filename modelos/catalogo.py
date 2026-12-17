"""
Catálogo de los modelos principales con parámetros por defecto razonables
y rejillas de hiperparámetros para optimizarlos.

Las claves de las rejillas llevan el prefijo 'modelo__' porque los modelos
van dentro de un Pipeline cuyo último paso se llama 'modelo'.
"""

from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


# ---------------------------------------------------------------------------
# Clasificación
# ---------------------------------------------------------------------------

def modelos_clasificacion(random_state: int = 42) -> dict:
    return {
        "logistica":      LogisticRegression(max_iter=2000),
        "knn":            KNeighborsClassifier(),
        "arbol":          DecisionTreeClassifier(random_state=random_state),
        "random_forest":  RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=random_state),
        "gradient_boost": HistGradientBoostingClassifier(random_state=random_state),
        "svm":            SVC(random_state=random_state),  # sin probabilidades: la ROC usa decision_function
        "naive_bayes":    GaussianNB(),
    }


GRID_CLASIFICACION = {
    "logistica": {
        "modelo__C": loguniform(1e-3, 1e2),
        "modelo__class_weight": [None, "balanced"],
    },
    "knn": {
        "modelo__n_neighbors": randint(3, 40),
        "modelo__weights": ["uniform", "distance"],
        "modelo__p": [1, 2],
    },
    "arbol": {
        "modelo__max_depth": [None, 3, 5, 8, 12, 20],
        "modelo__min_samples_leaf": randint(1, 30),
        "modelo__criterion": ["gini", "entropy"],
    },
    "random_forest": {
        "modelo__n_estimators": randint(100, 600),
        "modelo__max_depth": [None, 5, 10, 20, 30],
        "modelo__min_samples_leaf": randint(1, 10),
        "modelo__max_features": ["sqrt", "log2", 0.5],
    },
    "gradient_boost": {
        "modelo__learning_rate": loguniform(0.01, 0.3),
        "modelo__max_iter": randint(100, 600),
        "modelo__max_depth": [None, 3, 5, 8],
        "modelo__l2_regularization": loguniform(1e-4, 10),
    },
    "svm": {
        "modelo__C": loguniform(1e-2, 1e2),
        "modelo__gamma": ["scale", "auto"],
        "modelo__kernel": ["rbf", "linear"],
    },
    "naive_bayes": {
        "modelo__var_smoothing": loguniform(1e-11, 1e-6),
    },
}


# ---------------------------------------------------------------------------
# Regresión
# ---------------------------------------------------------------------------

def modelos_regresion(random_state: int = 42) -> dict:
    return {
        "lineal":         LinearRegression(),
        "ridge":          Ridge(),
        "lasso":          Lasso(max_iter=10_000),
        "knn":            KNeighborsRegressor(),
        "arbol":          DecisionTreeRegressor(random_state=random_state),
        "random_forest":  RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=random_state),
        "gradient_boost": HistGradientBoostingRegressor(random_state=random_state),
        "svm":            SVR(),
    }


GRID_REGRESION = {
    "lineal": {},                                    # no tiene hiperparámetros que ajustar
    "ridge":  {"modelo__alpha": loguniform(1e-3, 1e3)},
    "lasso":  {"modelo__alpha": loguniform(1e-4, 10)},
    "knn": {
        "modelo__n_neighbors": randint(3, 40),
        "modelo__weights": ["uniform", "distance"],
        "modelo__p": [1, 2],
    },
    "arbol": {
        "modelo__max_depth": [None, 3, 5, 8, 12, 20],
        "modelo__min_samples_leaf": randint(1, 30),
    },
    "random_forest": {
        "modelo__n_estimators": randint(100, 600),
        "modelo__max_depth": [None, 5, 10, 20, 30],
        "modelo__min_samples_leaf": randint(1, 10),
        "modelo__max_features": [1.0, "sqrt", 0.5],
    },
    "gradient_boost": {
        "modelo__learning_rate": loguniform(0.01, 0.3),
        "modelo__max_iter": randint(100, 600),
        "modelo__max_depth": [None, 3, 5, 8],
        "modelo__l2_regularization": loguniform(1e-4, 10),
    },
    "svm": {
        "modelo__C": loguniform(1e-1, 1e3),
        "modelo__epsilon": uniform(0.01, 0.5),
        "modelo__kernel": ["rbf", "linear"],
    },
}


def obtener_modelos(tipo: str, random_state: int = 42) -> dict:
    """tipo: 'clasificacion' | 'regresion'"""
    if tipo == "clasificacion":
        return modelos_clasificacion(random_state)
    if tipo == "regresion":
        return modelos_regresion(random_state)
    raise ValueError("tipo debe ser 'clasificacion' o 'regresion'")


def obtener_grid(tipo: str, nombre: str) -> dict:
    grids = GRID_CLASIFICACION if tipo == "clasificacion" else GRID_REGRESION
    return grids[nombre]