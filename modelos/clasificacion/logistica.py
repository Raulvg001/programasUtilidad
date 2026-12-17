"""
REGRESIÓN LOGÍSTICA (clasificación)
===================================

QUÉ ES
    A pesar del nombre, es un modelo de clasificación. Calcula una suma
    ponderada de las variables (como una regresión lineal) y la pasa por la
    función sigmoide, que la convierte en una probabilidad entre 0 y 1.
    Si la probabilidad supera 0.5, predice la clase positiva.
    Con más de dos clases entrena una versión multinomial (softmax).

CUÁNDO USARLO
    - Como modelo base (baseline): siempre conviene probarlo primero.
    - Cuando necesitas explicar el modelo: cada coeficiente dice cuánto y en
      qué sentido influye cada variable.
    - Datos donde las clases se separan de forma más o menos lineal.
    - Muchas columnas y pocas filas (con regularización aguanta bien).

VENTAJAS
    + Muy rápido de entrenar y de predecir.
    + Interpretable (coeficientes) y da probabilidades bien calibradas.
    + Difícil de sobreajustar gracias a la regularización.

INCONVENIENTES
    - Solo capta relaciones lineales (salvo que crees tú variables nuevas).
    - NECESITA datos escalados (el preprocesador ya lo hace).
    - Sensible a variables muy correlacionadas (los coeficientes se vuelven inestables).

HIPERPARÁMETROS CLAVE
    C              inversa de la regularización. C pequeño = modelo más simple
                   (más regularización); C grande = se ajusta más a los datos.
    l1_ratio       tipo de regularización: 0 = L2 (Ridge, reparte el peso entre
                   variables), 1 = L1 (Lasso, pone a 0 las que no aportan),
                   intermedio = mezcla (Elastic Net). Requiere solver='saga'.
    class_weight   'balanced' si las clases están muy desequilibradas.

PROBARLO (desde la raíz del repo):
    python -m modelos.clasificacion.logistica
"""

from scipy.stats import loguniform
from sklearn.linear_model import LogisticRegression

NOMBRE = "logistica"
TIPO = "clasificacion"

MODELO = LogisticRegression(solver="saga", l1_ratio=0, max_iter=5000)

GRID = {
    "modelo__C": loguniform(1e-3, 1e2),
    "modelo__l1_ratio": [0, 0.5, 1],
    "modelo__class_weight": [None, "balanced"],
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd
    from sklearn.datasets import load_breast_cancer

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

    print("\n--- Coeficientes (variables escaladas, así que son comparables entre sí) ---")
    pipe = busqueda.best_estimator_
    coef = pd.Series(pipe.named_steps["modelo"].coef_[0],
                     index=pipe.named_steps["prep"].get_feature_names_out())
    print("Positivo = empuja hacia la clase 1, negativo = hacia la clase 0")
    print(coef.reindex(coef.abs().sort_values(ascending=False).index).head(8).round(3))
    print(f"Variables descartadas (coef = 0): {(coef == 0).sum()} de {len(coef)}")