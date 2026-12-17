"""
GRADIENT BOOSTING (regresión) - versión HistGradientBoosting de sklearn
=======================================================================

QUÉ ES
    Construye árboles pequeños uno detrás de otro. Cada árbol nuevo intenta
    predecir el error (residuo) que todavía cometen los anteriores. La predicción
    final es la suma de todos, cada uno multiplicado por el learning_rate.
    La versión "Hist" agrupa los valores en intervalos y es muy rápida.
    Es la misma idea que XGBoost y LightGBM.

CUÁNDO USARLO
    - Datos tabulares cuando buscas el mejor rendimiento posible.
    - Datasets medianos y grandes.
    - Datos con nulos (los maneja de forma nativa).

VENTAJAS
    + Normalmente el modelo más preciso en tablas.
    + Rápido con muchos datos. No necesita escalar.
    + Parada temprana automática con datasets de más de 10.000 filas.
    + Permite otras funciones de pérdida (absolute_error, quantile, poisson...).

INCONVENIENTES
    - Más sensible a los hiperparámetros que random forest.
    - Puede sobreajustar con learning_rate alto y muchos árboles.
    - Con pocos datos (cientos de filas) a veces no supera a modelos más simples.
    - No extrapola fuera del rango de train.

HIPERPARÁMETROS CLAVE
    learning_rate      cuánto aporta cada árbol. Bajo = más preciso y necesita más árboles.
    max_iter           nº máximo de árboles.
    max_leaf_nodes     tamaño de cada árbol.
    min_samples_leaf   mínimo de filas por hoja. Subirlo evita sobreajuste.
    l2_regularization  penalización que suaviza el modelo.
    loss               'squared_error' (por defecto), 'absolute_error' (robusto a outliers),
                       'poisson' (conteos), 'quantile' (predecir percentiles).

PROBARLO (desde la raíz del repo):
    python -m modelos.regresion.gradient_boost
"""

from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingRegressor

NOMBRE = "gradient_boost"
TIPO = "regresion"

MODELO = HistGradientBoostingRegressor(early_stopping="auto", random_state=42)

GRID = {
    "modelo__learning_rate": loguniform(0.01, 0.3),
    "modelo__max_iter": randint(50, 600),
    "modelo__max_leaf_nodes": randint(4, 64),
    "modelo__max_depth": [None, 2, 3, 5, 8],
    "modelo__min_samples_leaf": randint(5, 60),
    "modelo__l2_regularization": loguniform(1e-4, 10),
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.datasets import load_diabetes

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_regresion
    from modelos.preprocesado import dividir

    df = load_diabetes(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_regresion(base, X_test, y_test)

    print("\n--- Efecto del learning_rate (300 árboles, sin parada temprana) ---")
    for lr in [0.01, 0.05, 0.1, 0.5]:
        m = entrenar(MODELO, X_train, y_train, learning_rate=lr, max_iter=300, early_stopping=False)
        print(f"  lr={lr:<5} R² train={m.score(X_train, y_train):.4f}  R² test={m.score(X_test, y_test):.4f}")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=20, cv=3)
    evaluar_regresion(busqueda.best_estimator_, X_test, y_test)