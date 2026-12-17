"""
ÁRBOL DE DECISIÓN (clasificación)
=================================

QUÉ ES
    Hace preguntas sobre las variables ("¿edad <= 35?") que van partiendo los
    datos en grupos cada vez más puros. Elige en cada paso la pregunta que mejor
    separa las clases (según gini o entropía). Cada hoja final predice la clase
    mayoritaria de las filas que caen en ella.

CUÁNDO USARLO
    - Cuando necesitas reglas que se puedan explicar a alguien sin conocimientos técnicos.
    - Para entender los datos: las primeras divisiones muestran lo más importante.
    - Como pieza base para entender random forest y gradient boosting.

VENTAJAS
    + Totalmente interpretable: se puede dibujar o imprimir como reglas si/no.
    + No necesita escalar ni transformar variables.
    + Capta relaciones no lineales e interacciones.

INCONVENIENTES
    - Sin límites se sobreajusta muchísimo (memoriza los datos de entrenamiento).
    - Inestable: un pequeño cambio en los datos puede dar un árbol muy distinto.
    - Suele rendir peor que random forest o gradient boosting.

HIPERPARÁMETROS CLAVE
    max_depth          profundidad máxima. Es el control principal del sobreajuste.
    min_samples_leaf   mínimo de filas por hoja. Subirlo da reglas más generales.
    criterion          'gini' o 'entropy': medida de pureza. Suelen dar resultados parecidos.
    ccp_alpha          poda: elimina ramas que aportan poco. 0 = sin poda.

PROBARLO (desde la raíz del repo):
    python -m modelos.clasificacion.arbol
"""

from scipy.stats import loguniform, randint
from sklearn.tree import DecisionTreeClassifier

NOMBRE = "arbol"
TIPO = "clasificacion"

MODELO = DecisionTreeClassifier(random_state=42)

GRID = {
    "modelo__max_depth": [None, 2, 3, 4, 5, 8, 12],
    "modelo__min_samples_leaf": randint(1, 30),
    "modelo__criterion": ["gini", "entropy"],
    "modelo__ccp_alpha": [0.0, *loguniform(1e-4, 1e-1).rvs(5, random_state=0)],
    "modelo__class_weight": [None, "balanced"],
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer
    from sklearn.tree import export_text

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_clasificacion
    from modelos.preprocesado import dividir

    df = load_breast_cancer(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Sin límites: se sobreajusta ---")
    base = entrenar(MODELO, X_train, y_train)
    print(f"Accuracy en train: {base.score(X_train, y_train):.4f}  <- memoriza")
    print(f"Accuracy en test:  {base.score(X_test, y_test):.4f}")
    print(f"Profundidad: {base.named_steps['modelo'].get_depth()}  Hojas: {base.named_steps['modelo'].get_n_leaves()}")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=20, cv=3)
    evaluar_clasificacion(busqueda.best_estimator_, X_test, y_test, verbose=False)

    print("\n--- Reglas de un árbol de profundidad 3 (legible) ---")
    corto = entrenar(MODELO, X_train, y_train, max_depth=3)
    print(export_text(corto.named_steps["modelo"],
                      feature_names=list(corto.named_steps["prep"].get_feature_names_out())))
    print("OJO: los umbrales están en valores escalados (el preprocesador estandariza).")
    print("Para reglas con los valores originales: crear_pipeline(MODELO, X, escalar=False).")