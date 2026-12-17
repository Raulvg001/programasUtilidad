"""
SVR - MÁQUINA DE VECTORES DE SOPORTE (regresión)
================================================

QUÉ ES
    Busca una función lo más "plana" posible que deje la mayoría de los puntos
    dentro de un tubo de anchura epsilon alrededor de la predicción. Los errores
    dentro del tubo no cuentan; solo penaliza los puntos que se salen.
    Con kernel 'rbf' la función puede ser curva.

    IMPORTANTE: aquí el modelo va envuelto en TransformedTargetRegressor, que
    también escala el OBJETIVO (y) antes de entrenar y deshace el escalado al
    predecir. SVR es muy sensible a la escala de y: sin esto, C y epsilon
    tendrían que ajustarse a mano según si y va de 0 a 1 o de 0 a 1.000.000.

CUÁNDO USARLO
    - Datasets pequeños y medianos con relaciones no lineales.
    - Muchas columnas en relación al número de filas.

VENTAJAS
    + Robusto a outliers en y (los errores dentro del tubo no cuentan).
    + Bueno con pocos datos y muchas dimensiones.

INCONVENIENTES
    - Muy lento con muchos datos (más de unas decenas de miles de filas).
    - NECESITA escalar X (preprocesador) e y (TransformedTargetRegressor).
    - Sensible a C, epsilon y gamma.

HIPERPARÁMETROS CLAVE (con el prefijo modelo__regressor__ por el envoltorio)
    C         penalización de los puntos fuera del tubo. Grande = se ajusta más (sobreajuste).
    epsilon   anchura del tubo (en unidades de y escalada, es decir, desviaciones típicas).
    kernel    'rbf' (curvo) o 'linear'.
    gamma     alcance de cada punto en 'rbf'. Grande = función muy irregular.

PROBARLO (desde la raíz del repo):
    python -m modelos.regresion.svm
"""

from scipy.stats import loguniform, uniform
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

NOMBRE = "svm"
TIPO = "regresion"

MODELO = TransformedTargetRegressor(regressor=SVR(kernel="rbf"), transformer=StandardScaler())

GRID = {
    "modelo__regressor__C": loguniform(1e-2, 1e2),
    "modelo__regressor__epsilon": uniform(0.01, 0.5),
    "modelo__regressor__kernel": ["rbf", "linear"],
    "modelo__regressor__gamma": ["scale", *loguniform(1e-3, 1e0).rvs(5, random_state=0)],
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

    print("\n--- Por qué escalar y: SVR sin y escalada vs con y escalada ---")
    sin = entrenar(SVR(), X_train, y_train)
    con = entrenar(MODELO, X_train, y_train)
    print(f"  SVR solo:                 R² test={sin.score(X_test, y_test):.4f}")
    print(f"  SVR + escalado de y:      R² test={con.score(X_test, y_test):.4f}")

    print("\n--- Con parámetros por defecto ---")
    evaluar_regresion(con, X_test, y_test)

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=20, cv=3)
    evaluar_regresion(busqueda.best_estimator_, X_test, y_test)