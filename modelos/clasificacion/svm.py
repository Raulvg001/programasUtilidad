"""
MÁQUINA DE VECTORES DE SOPORTE - SVM (clasificación)
====================================================

QUÉ ES
    Busca la frontera que separa las clases dejando el mayor margen posible
    entre ellas. Solo importan los puntos más cercanos a la frontera (los
    "vectores de soporte"). Con un kernel (por ejemplo 'rbf') proyecta los
    datos a un espacio donde sí se pueden separar con una frontera recta,
    lo que le permite dibujar fronteras curvas en el espacio original.

CUÁNDO USARLO
    - Datasets pequeños y medianos (hasta unas decenas de miles de filas).
    - Muchas columnas en relación al número de filas (texto, genética...).
    - Cuando las clases tienen una frontera clara pero no lineal.

VENTAJAS
    + Muy preciso en datasets pequeños y medianos.
    + Funciona bien con muchas dimensiones.
    + El kernel permite fronteras de cualquier forma.

INCONVENIENTES
    - Lento con muchos datos (el tiempo crece mucho con el nº de filas).
    - NECESITA datos escalados (el preprocesador ya lo hace).
    - No da probabilidades directamente (usa decision_function; la ROC funciona igual).
    - Poco interpretable con kernel no lineal.

HIPERPARÁMETROS CLAVE
    C        cuánto penaliza los errores. C grande = intenta acertar todos los puntos
             de train (riesgo de sobreajuste); C pequeño = margen más amplio y suave.
    kernel   'rbf' (curvo, el habitual), 'linear' (recto, rápido), 'poly' (polinómico).
    gamma    alcance de cada punto en 'rbf'. Grande = frontera muy pegada a los
             puntos (sobreajuste); pequeño = frontera más suave.

PROBARLO (desde la raíz del repo):
    python -m modelos.clasificacion.svm
"""

from scipy.stats import loguniform
from sklearn.svm import SVC

NOMBRE = "svm"
TIPO = "clasificacion"

MODELO = SVC(kernel="rbf", random_state=42)

GRID = {
    "modelo__C": loguniform(1e-2, 1e3),
    "modelo__kernel": ["rbf", "linear"],
    "modelo__gamma": ["scale", *loguniform(1e-4, 1e0).rvs(5, random_state=0)],
    "modelo__class_weight": [None, "balanced"],
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_clasificacion
    from modelos.preprocesado import dividir

    df = load_breast_cancer(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_clasificacion(base, X_test, y_test)
    print(f"Vectores de soporte: {base.named_steps['modelo'].n_support_.sum()} de {len(X_train)} filas")

    print("\n--- Efecto de C (rbf) ---")
    for C in [0.01, 1, 100, 10_000]:
        m = entrenar(MODELO, X_train, y_train, C=C)
        print(f"  C={C:<7} train={m.score(X_train, y_train):.4f}  test={m.score(X_test, y_test):.4f}")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=15, cv=3)
    evaluar_clasificacion(busqueda.best_estimator_, X_test, y_test, verbose=False)