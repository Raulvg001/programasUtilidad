"""
LIGHTGBM (regresión) - librería lightgbm (Microsoft)
====================================================

QUÉ ES
    Gradient boosting que crece los árboles "por hojas" (divide siempre la hoja
    que más reduce el error) y trabaja con histogramas. Muy rápido con datos
    grandes. Ver clasificacion/lgbm.py para más detalle.

CUÁNDO USARLO
    - Datasets grandes: suele ser el boosting más rápido.
    - Muchas variables categóricas.
    - Otras pérdidas: objective='l1' (robusto), 'huber', 'poisson', 'quantile', 'tweedie'.

VENTAJAS
    + Muy rápido y preciso. Poca memoria.
    + Maneja nulos.

INCONVENIENTES
    - OJO: MODELO usa n_jobs=1 a propósito. Dentro de optimizar()/comparar_modelos(),
      que ya lanzan varios procesos, n_jobs=-1 satura la CPU y puede quedarse colgado.
      Para entrenar un solo modelo grande: entrenar(MODELO, X, y, n_jobs=-1).
    - Con pocos datos sobreajusta con facilidad: limita num_leaves y sube min_child_samples.
    - No extrapola fuera del rango de train.
    - Librería externa: pip install lightgbm.

HIPERPARÁMETROS CLAVE
    num_leaves          principal control de complejidad.
    min_child_samples   mínimo de filas por hoja (subirlo con datasets pequeños).
    learning_rate, n_estimators, subsample, colsample_bytree, reg_alpha, reg_lambda
                        igual que en clasificación.

PROBARLO (desde la raíz del repo):
    pip install lightgbm
    python -m modelos.regresion.lgbm
"""

from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform

NOMBRE = "lightgbm"
TIPO = "regresion"

MODELO = LGBMRegressor(
    n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    n_jobs=1,          # 1 hilo: la búsqueda/CV ya paraleliza; con -1 en ambos se bloquea
    random_state=42, verbose=-1,
)

GRID = {
    "modelo__n_estimators": randint(100, 800),
    "modelo__learning_rate": loguniform(0.01, 0.3),
    "modelo__num_leaves": randint(4, 64),
    "modelo__max_depth": [-1, 3, 5, 8],
    "modelo__min_child_samples": randint(5, 80),
    "modelo__subsample": uniform(0.5, 0.5),
    "modelo__colsample_bytree": uniform(0.5, 0.5),
    "modelo__reg_alpha": loguniform(1e-4, 10),
    "modelo__reg_lambda": loguniform(1e-4, 10),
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

    print("\n--- num_leaves con pocos datos (442 filas): más hojas = más sobreajuste ---")
    for hojas in [4, 15, 63]:
        m = entrenar(MODELO, X_train, y_train, num_leaves=hojas, min_child_samples=5)
        print(f"  num_leaves={hojas:<3} R² train={m.score(X_train, y_train):.4f}  R² test={m.score(X_test, y_test):.4f}")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=20, cv=3)
    evaluar_regresion(busqueda.best_estimator_, X_test, y_test)