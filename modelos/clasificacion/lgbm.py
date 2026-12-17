"""
LIGHTGBM (clasificación) - librería lightgbm (Microsoft)
========================================================

QUÉ ES
    Gradient boosting pensado para ser muy rápido con datos grandes. Dos
    diferencias con XGBoost:
      - Crece los árboles "por hojas" (leaf-wise): en cada paso divide la hoja
        que más reduce el error, aunque el árbol quede desequilibrado. Converge
        antes, pero puede sobreajustar más con pocos datos.
      - Agrupa los valores en histogramas y descarta filas con poco gradiente
        (GOSS), lo que lo hace muy rápido.

CUÁNDO USARLO
    - Datasets grandes (cientos de miles o millones de filas): suele ser el más rápido.
    - Muchas columnas categóricas (tiene soporte nativo para ellas).
    - Como alternativa a XGBoost para comparar.

VENTAJAS
    + Muy rápido y con poco consumo de memoria.
    + Muy preciso en tablas.
    + Acepta etiquetas de texto directamente y maneja nulos.

INCONVENIENTES
    - OJO: MODELO usa n_jobs=1 a propósito. Dentro de optimizar()/comparar_modelos(),
      que ya lanzan varios procesos, n_jobs=-1 satura la CPU y puede quedarse colgado.
      Para entrenar un solo modelo grande: entrenar(MODELO, X, y, n_jobs=-1).
    - Con pocos datos (menos de ~10.000 filas) sobreajusta con facilidad:
      hay que limitar num_leaves y subir min_child_samples.
    - Librería externa: pip install lightgbm.

HIPERPARÁMETROS CLAVE
    n_estimators        nº de árboles.
    learning_rate       cuánto aporta cada árbol.
    num_leaves          nº máximo de hojas por árbol. EL parámetro principal de complejidad
                        (debería ser menor que 2^max_depth).
    max_depth           límite de profundidad (-1 = sin límite).
    min_child_samples   mínimo de filas por hoja. Subirlo con datasets pequeños.
    subsample           fracción de filas por árbol (necesita subsample_freq > 0).
    colsample_bytree    fracción de columnas por árbol.
    reg_alpha/lambda    regularización L1 / L2.
    class_weight        'balanced' para clases desequilibradas.

PROBARLO (desde la raíz del repo):
    pip install lightgbm
    python -m modelos.clasificacion.lgbm
"""

from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform

NOMBRE = "lightgbm"
TIPO = "clasificacion"

MODELO = LGBMClassifier(
    n_estimators=300, learning_rate=0.05, num_leaves=31,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    n_jobs=1,          # 1 hilo: la búsqueda/CV ya paraleliza; con -1 en ambos se bloquea
    random_state=42, verbose=-1,
)

GRID = {
    "modelo__n_estimators": randint(100, 800),
    "modelo__learning_rate": loguniform(0.01, 0.3),
    "modelo__num_leaves": randint(8, 128),
    "modelo__max_depth": [-1, 4, 6, 8, 12],
    "modelo__min_child_samples": randint(5, 100),
    "modelo__subsample": uniform(0.5, 0.5),
    "modelo__colsample_bytree": uniform(0.5, 0.5),
    "modelo__reg_alpha": loguniform(1e-4, 10),
    "modelo__reg_lambda": loguniform(1e-4, 10),
    "modelo__class_weight": [None, "balanced"],
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    from sklearn.datasets import load_breast_cancer, make_classification

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_clasificacion
    from modelos.preprocesado import dividir

    df = load_breast_cancer(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_clasificacion(base, X_test, y_test)

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=15, cv=3)
    evaluar_clasificacion(busqueda.best_estimator_, X_test, y_test, verbose=False)

    print("\n--- Velocidad con datos grandes (200.000 filas, 30 columnas) ---")
    import pandas as pd
    Xg, yg = make_classification(n_samples=200_000, n_features=30, random_state=0)
    Xg = pd.DataFrame(Xg).add_prefix("x")
    inicio = time.perf_counter()
    entrenar(MODELO, Xg, pd.Series(yg), n_jobs=-1)   # un solo modelo: todos los núcleos
    print(f"Entrenado en {time.perf_counter() - inicio:.1f} s")