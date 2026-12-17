"""
ÁRBOL DE DECISIÓN (regresión)
=============================

QUÉ ES
    Igual que en clasificación: va partiendo los datos con preguntas sobre las
    variables ("¿bmi <= 0.02?"). En regresión elige el corte que más reduce el
    error cuadrático, y cada hoja predice la media de las filas que caen en ella.
    El resultado es una función "en escalones".

CUÁNDO USARLO
    - Cuando necesitas reglas explicables.
    - Para explorar qué variables y umbrales importan.
    - Como pieza base para entender random forest y gradient boosting.

VENTAJAS
    + Totalmente interpretable.
    + No necesita escalar.
    + Capta relaciones no lineales e interacciones.

INCONVENIENTES
    - Sin límites se sobreajusta muchísimo.
    - Predicciones en escalones: no da valores intermedios suaves.
    - No extrapola fuera del rango de train.
    - Inestable ante pequeños cambios en los datos.

HIPERPARÁMETROS CLAVE
    max_depth          profundidad máxima. El control principal del sobreajuste.
    min_samples_leaf   mínimo de filas por hoja. Subirlo da predicciones más estables.
    ccp_alpha          poda de ramas poco útiles.
    criterion          'squared_error' (por defecto), 'absolute_error' (más robusto a outliers).

PROBARLO (desde la raíz del repo):
    python -m modelos.regresion.arbol
"""

from scipy.stats import randint
from sklearn.tree import DecisionTreeRegressor

NOMBRE = "arbol"
TIPO = "regresion"

MODELO = DecisionTreeRegressor(random_state=42)

GRID = {
    "modelo__max_depth": [None, 2, 3, 4, 5, 8, 12],
    "modelo__min_samples_leaf": randint(1, 40),
    "modelo__criterion": ["squared_error", "absolute_error"],
    "modelo__ccp_alpha": [0.0, 1.0, 5.0, 10.0, 25.0],
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.datasets import load_diabetes
    from sklearn.tree import export_text

    from modelos.entrenamiento import crear_pipeline, entrenar, optimizar
    from modelos.evaluacion import evaluar_regresion
    from modelos.preprocesado import dividir

    df = load_diabetes(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Sin límites: se sobreajusta ---")
    base = entrenar(MODELO, X_train, y_train)
    print(f"R² en train: {base.score(X_train, y_train):.4f}  <- memoriza")
    print(f"R² en test:  {base.score(X_test, y_test):.4f}")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=25, cv=5)
    evaluar_regresion(busqueda.best_estimator_, X_test, y_test)

    print("\n--- Reglas de un árbol de profundidad 2, con valores originales ---")
    corto = crear_pipeline(DecisionTreeRegressor(max_depth=2, random_state=42), X_train, escalar=False)
    corto.fit(X_train, y_train)
    print(export_text(corto.named_steps["modelo"],
                      feature_names=list(corto.named_steps["prep"].get_feature_names_out())))
    print("'value' es la predicción (media del objetivo) de cada hoja.")