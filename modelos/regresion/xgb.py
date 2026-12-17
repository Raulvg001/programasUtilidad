"""
XGBOOST (regresión) - librería xgboost
======================================

QUÉ ES
    Gradient boosting muy optimizado: árboles que se construyen uno tras otro,
    cada uno corrigiendo el error (residuo) de los anteriores, con
    regularización en las hojas, submuestreo de filas y columnas y manejo
    nativo de nulos.

CUÁNDO USARLO
    - Datos tabulares cuando buscas el máximo rendimiento.
    - Comparar contra el gradient_boost de sklearn y LightGBM.
    - Otras funciones de pérdida: objective='reg:absoluteerror' (robusto a
      outliers), 'count:poisson' (conteos), 'reg:quantileerror' (percentiles).

VENTAJAS
    + Muy preciso y con mucha regularización disponible.
    + Maneja nulos. No necesita escalar.

INCONVENIENTES
    - MODELO usa n_jobs=1 a propósito para no saturar la CPU dentro de optimizar()
      y comparar_modelos(). Para un solo modelo grande: entrenar(MODELO, X, y, n_jobs=-1).
    - Muchos hiperparámetros; sobreajusta con facilidad en datasets pequeños.
    - No extrapola fuera del rango de train.
    - Librería externa: pip install xgboost.

HIPERPARÁMETROS CLAVE
    n_estimators, learning_rate, max_depth   los tres principales (ver clasificacion/xgb.py).
    min_child_weight   peso mínimo por hoja. Subirlo = más conservador.
    subsample          fracción de filas por árbol.
    colsample_bytree   fracción de columnas por árbol.
    gamma              mejora mínima para hacer un corte.
    reg_alpha/lambda   regularización L1 / L2.

PROBARLO (desde la raíz del repo):
    pip install xgboost
    python -m modelos.regresion.xgb
"""

from scipy.stats import loguniform, randint, uniform
from xgboost import XGBRegressor

NOMBRE = "xgboost"
TIPO = "regresion"

MODELO = XGBRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=4,
    subsample=0.8, colsample_bytree=0.8,
    n_jobs=1,          # 1 hilo: optimizar()/comparar_modelos() ya paralelizan por procesos
    random_state=42, verbosity=0,
)

GRID = {
    "modelo__n_estimators": randint(100, 800),
    "modelo__learning_rate": loguniform(0.01, 0.3),
    "modelo__max_depth": randint(2, 8),
    "modelo__min_child_weight": randint(1, 20),
    "modelo__subsample": uniform(0.5, 0.5),
    "modelo__colsample_bytree": uniform(0.5, 0.5),
    "modelo__gamma": loguniform(1e-3, 5),
    "modelo__reg_alpha": loguniform(1e-4, 10),
    "modelo__reg_lambda": loguniform(1e-2, 10),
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
    print(f"R² train={base.score(X_train, y_train):.4f}  <- compara con test para ver sobreajuste")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=20, cv=3)
    evaluar_regresion(busqueda.best_estimator_, X_test, y_test)