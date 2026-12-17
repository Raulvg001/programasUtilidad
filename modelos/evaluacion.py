"""Métricas y gráficos para evaluar modelos sobre el conjunto de test."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay,
    accuracy_score, classification_report, f1_score, mean_absolute_error,
    mean_absolute_percentage_error, precision_score, r2_score, recall_score,
    roc_auc_score, root_mean_squared_error,
)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def evaluar_clasificacion(modelo, X_test, y_test, verbose: bool = True) -> dict:
    """accuracy, precision, recall, f1 (ponderadas por clase) y ROC AUC si el modelo da probabilidades."""
    pred = modelo.predict(X_test)
    res = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, pred, average="weighted", zero_division=0),
    }
    if hasattr(modelo, "predict_proba"):
        proba = modelo.predict_proba(X_test)
        if proba.shape[1] == 2:
            res["roc_auc"] = roc_auc_score(y_test, proba[:, 1])
        else:
            res["roc_auc"] = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
    elif hasattr(modelo, "decision_function") and len(np.unique(y_test)) == 2:
        # modelos sin probabilidades (ej. SVM): la ROC binaria se calcula con la puntuación
        res["roc_auc"] = roc_auc_score(y_test, modelo.decision_function(X_test))
    if verbose:
        print(classification_report(y_test, pred, zero_division=0))
        print("  ".join(f"{k}={v:.4f}" for k, v in res.items()))
    return res


def evaluar_regresion(modelo, X_test, y_test, verbose: bool = True) -> dict:
    """MAE, RMSE, R² y MAPE (este último solo tiene sentido si y no tiene valores cercanos a 0)."""
    pred = modelo.predict(X_test)
    res = {
        "mae": mean_absolute_error(y_test, pred),
        "rmse": root_mean_squared_error(y_test, pred),
        "r2": r2_score(y_test, pred),
        "mape": mean_absolute_percentage_error(y_test, pred),
    }
    if verbose:
        print("  ".join(f"{k}={v:.4f}" for k, v in res.items()))
    return res


def importancia_variables(modelo, X_test, y_test, n_repeats: int = 10, scoring: str | None = None,
                          random_state: int = 42) -> pd.DataFrame:
    """
    Importancia por permutación: cuánto empeora el modelo al desordenar cada columna.
    Funciona con cualquier modelo y sobre las columnas ORIGINALES (antes del one-hot).
    """
    r = permutation_importance(modelo, X_test, y_test, n_repeats=n_repeats, scoring=scoring,
                               random_state=random_state, n_jobs=-1)
    return (pd.DataFrame({"importancia": r.importances_mean, "std": r.importances_std}, index=X_test.columns)
            .sort_values("importancia", ascending=False))


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------

def _guardar_mostrar(fig, ruta, mostrar):
    fig.tight_layout()
    if ruta:
        from pathlib import Path
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta, dpi=150, bbox_inches="tight")
    if mostrar:
        plt.show()
    return fig


def plot_matriz_confusion(modelo, X_test, y_test, normalizar: bool = False, ruta=None, mostrar=True):
    """normalizar=True muestra % por fila (qué proporción de cada clase real acierta)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_estimator(modelo, X_test, y_test, ax=ax, cmap="Blues",
                                          normalize="true" if normalizar else None,
                                          values_format=".2f" if normalizar else "d")
    ax.set_title("Matriz de confusión")
    ax.grid(False)
    return _guardar_mostrar(fig, ruta, mostrar)


def plot_curva_roc(modelos: dict, X_test, y_test, ruta=None, mostrar=True):
    """Curvas ROC de uno o varios modelos (solo clasificación binaria). modelos = {nombre: modelo}"""
    fig, ax = plt.subplots(figsize=(7, 6))
    for nombre, m in modelos.items():
        RocCurveDisplay.from_estimator(m, X_test, y_test, ax=ax, name=nombre)
    ax.plot([0, 1], [0, 1], "k--", label="Azar")
    ax.set_title("Curva ROC")
    ax.legend()
    return _guardar_mostrar(fig, ruta, mostrar)


def plot_real_vs_pred(modelo, X_test, y_test, ruta=None, mostrar=True):
    """Regresión: dispersión real vs predicho (cuanto más pegado a la diagonal, mejor) y residuos."""
    pred = modelo.predict(X_test)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.scatter(y_test, pred, alpha=0.5)
    lim = [min(np.min(y_test), np.min(pred)), max(np.max(y_test), np.max(pred))]
    ax1.plot(lim, lim, "r--")
    ax1.set(xlabel="Real", ylabel="Predicho", title="Real vs predicho")
    residuos = np.asarray(y_test) - pred
    ax2.scatter(pred, residuos, alpha=0.5)
    ax2.axhline(0, color="r", ls="--")
    ax2.set(xlabel="Predicho", ylabel="Residuo (real - predicho)", title="Residuos")
    return _guardar_mostrar(fig, ruta, mostrar)


def plot_importancia(importancias: pd.DataFrame, top: int = 15, ruta=None, mostrar=True):
    """Barras horizontales con la salida de importancia_variables()."""
    datos = importancias.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.4 * len(datos))))
    ax.barh(datos.index.astype(str), datos["importancia"], xerr=datos["std"])
    ax.set_title("Importancia de variables (permutación)")
    return _guardar_mostrar(fig, ruta, mostrar)