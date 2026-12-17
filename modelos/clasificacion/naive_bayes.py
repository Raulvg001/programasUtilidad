"""
NAIVE BAYES GAUSSIANO (clasificación)
=====================================

QUÉ ES
    Aplica el teorema de Bayes: calcula la probabilidad de cada clase dadas las
    variables y elige la más probable. Es "naive" (ingenuo) porque supone que
    las variables son independientes entre sí dentro de cada clase, algo que
    casi nunca es verdad, pero aun así suele funcionar sorprendentemente bien.
    La versión gaussiana supone que cada variable numérica sigue una
    distribución normal dentro de cada clase.

CUÁNDO USARLO
    - Baseline rapidísimo para comparar con otros modelos.
    - Muy pocos datos de entrenamiento.
    - Clasificación de texto (con MultinomialNB, otra variante de sklearn).

VENTAJAS
    + Entrena y predice en milisegundos, incluso con millones de filas.
    + Funciona con muy pocos datos.
    + Casi no tiene hiperparámetros.

INCONVENIENTES
    - La suposición de independencia falla con variables correlacionadas:
      cuenta la misma información varias veces.
    - Las probabilidades que da suelen ser extremas (muy cerca de 0 o 1) y poco fiables.
    - Normalmente queda por debajo de los demás modelos en precisión.

HIPERPARÁMETROS CLAVE
    var_smoothing   añade una pequeña varianza a todas las variables para estabilizar
                    el cálculo. Es prácticamente el único que se ajusta.

PROBARLO (desde la raíz del repo):
    python -m modelos.clasificacion.naive_bayes
"""

from scipy.stats import loguniform
from sklearn.naive_bayes import GaussianNB

NOMBRE = "naive_bayes"
TIPO = "clasificacion"

MODELO = GaussianNB()

GRID = {
    "modelo__var_smoothing": loguniform(1e-12, 1e-2),
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    import numpy as np
    from sklearn.datasets import load_breast_cancer

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_clasificacion
    from modelos.preprocesado import dividir

    df = load_breast_cancer(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    inicio = time.perf_counter()
    base = entrenar(MODELO, X_train, y_train)
    print(f"Entrenado en {(time.perf_counter() - inicio) * 1000:.1f} ms")
    evaluar_clasificacion(base, X_test, y_test)

    print("\n--- Probabilidades extremas ---")
    proba = base.predict_proba(X_test)[:, 1]
    extremas = ((proba < 0.01) | (proba > 0.99)).mean()
    print(f"{extremas:.0%} de las predicciones tienen probabilidad < 1% o > 99%")
    print("Si necesitas probabilidades fiables, no uses estas tal cual.")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=15, cv=3)
    evaluar_clasificacion(busqueda.best_estimator_, X_test, y_test, verbose=False)