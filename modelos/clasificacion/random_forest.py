"""
RANDOM FOREST (clasificación)
=============================

QUÉ ES
    Un conjunto de muchos árboles de decisión. Cada árbol se entrena con una
    muestra aleatoria de las filas (bootstrap) y, en cada corte, solo mira un
    subconjunto aleatorio de columnas. La predicción final es la votación de
    todos los árboles. Al promediar árboles distintos se reduce mucho el
    sobreajuste que tiene un árbol solo.

CUÁNDO USARLO
    - Primer modelo "serio" casi para cualquier tabla: funciona bien sin tocar nada.
    - Datos con relaciones no lineales e interacciones entre variables.
    - Cuando quieres una idea rápida de qué variables importan.

VENTAJAS
    + No necesita escalar los datos.
    + Aguanta outliers y variables irrelevantes.
    + Poco sensible a los hiperparámetros: los valores por defecto ya van bien.

INCONVENIENTES
    - Más lento y pesado que un modelo lineal (cientos de árboles).
    - Menos interpretable que un árbol solo o una regresión logística.
    - En tablas grandes suele quedar algo por debajo de gradient boosting.

HIPERPARÁMETROS CLAVE
    n_estimators      nº de árboles. Más = mejor y más lento; a partir de ~300 mejora poco.
    max_depth         profundidad máxima. None = sin límite. Bajarla reduce sobreajuste.
    min_samples_leaf  mínimo de filas en cada hoja. Subirlo suaviza el modelo.
    max_features      columnas candidatas en cada corte ('sqrt' es el estándar).
    class_weight      'balanced' si las clases están muy desequilibradas.

PROBARLO (desde la raíz del repo):
    python -m modelos.clasificacion.random_forest
"""

from scipy.stats import randint
from sklearn.ensemble import RandomForestClassifier

NOMBRE = "random_forest"
TIPO = "clasificacion"

MODELO = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=42)

GRID = {
    "modelo__n_estimators": randint(100, 600),
    "modelo__max_depth": [None, 5, 10, 20, 30],
    "modelo__min_samples_leaf": randint(1, 10),
    "modelo__max_features": ["sqrt", "log2", 0.5],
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

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=15, cv=3)
    evaluar_clasificacion(busqueda.best_estimator_, X_test, y_test, verbose=False)

    print("\n--- Variables más importantes (importancia propia del bosque) ---")
    import pandas as pd
    pipe = busqueda.best_estimator_
    imp = pd.Series(pipe.named_steps["modelo"].feature_importances_,
                    index=pipe.named_steps["prep"].get_feature_names_out())
    print(imp.sort_values(ascending=False).head(5).round(3))