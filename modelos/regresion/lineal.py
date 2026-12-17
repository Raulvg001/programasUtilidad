"""
REGRESIÓN LINEAL (regresión)
============================

QUÉ ES
    Predice el objetivo como una suma ponderada de las variables más una
    constante:  y = b0 + b1*x1 + b2*x2 + ...
    Busca los pesos (coeficientes) que minimizan la suma de los errores al
    cuadrado (mínimos cuadrados ordinarios, OLS).

CUÁNDO USARLO
    - Siempre como baseline: si un modelo complejo no lo supera, no merece la pena.
    - Cuando la relación entre variables y objetivo es aproximadamente lineal.
    - Cuando necesitas explicar el efecto de cada variable con un número.

VENTAJAS
    + Instantáneo y totalmente interpretable.
    + Sin hiperparámetros que ajustar.
    + Base teórica sólida (intervalos de confianza, tests... con statsmodels).

INCONVENIENTES
    - Solo capta relaciones lineales.
    - Muy sensible a outliers (el error al cuadrado los amplifica).
    - Con variables muy correlacionadas los coeficientes se vuelven inestables
      (en ese caso usa ridge o lasso).
    - Puede predecir valores imposibles (negativos, por ejemplo).

HIPERPARÁMETROS CLAVE
    Ninguno relevante. fit_intercept=False solo si sabes que la recta pasa por 0.
    Si necesitas regularización, usa ridge.py o lasso.py.

PROBARLO (desde la raíz del repo):
    python -m modelos.regresion.lineal
"""

from sklearn.linear_model import LinearRegression

NOMBRE = "lineal"
TIPO = "regresion"

MODELO = LinearRegression()

GRID = {}  # no tiene hiperparámetros que merezca la pena optimizar


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd
    from sklearn.datasets import load_diabetes

    from modelos.entrenamiento import entrenar
    from modelos.evaluacion import evaluar_regresion
    from modelos.preprocesado import dividir

    df = load_diabetes(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Entrenamiento y evaluación ---")
    modelo = entrenar(MODELO, X_train, y_train)
    evaluar_regresion(modelo, X_test, y_test)

    print("\n--- Coeficientes (variables escaladas: comparables entre sí) ---")
    lr = modelo.named_steps["modelo"]
    coef = pd.Series(lr.coef_, index=modelo.named_steps["prep"].get_feature_names_out())
    print(f"Constante (b0): {lr.intercept_:.2f}  = predicción para un paciente 'medio'")
    print("Cuánto sube/baja la predicción por cada desviación típica que sube la variable:")
    print(coef.reindex(coef.abs().sort_values(ascending=False).index).round(2))