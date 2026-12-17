"""
GRADIENT BOOSTING (clasificación) - versión HistGradientBoosting de sklearn
===========================================================================

QUÉ ES
    Construye árboles pequeños uno detrás de otro. Cada árbol nuevo se centra
    en corregir los errores que cometen los anteriores. La predicción final es
    la suma de todos ellos, cada uno multiplicado por el learning_rate.
    La versión "Hist" agrupa los valores de cada variable en intervalos
    (histogramas), lo que la hace muy rápida con muchos datos.
    Es la misma idea que XGBoost y LightGBM.

CUÁNDO USARLO
    - Datos tabulares cuando buscas el máximo rendimiento: suele ser el mejor.
    - Datasets medianos y grandes (decenas de miles de filas o más).
    - Datos con nulos: los maneja de forma nativa.

VENTAJAS
    + Normalmente el modelo más preciso en tablas.
    + Rápido incluso con muchos datos.
    + No necesita escalar. Admite nulos sin imputar.
    + Parada temprana: deja de añadir árboles cuando ya no mejora.

INCONVENIENTES
    - Más hiperparámetros y más sensible a ellos que random forest.
    - Puede sobreajustar si learning_rate es alto y hay muchos árboles.
    - Menos interpretable.

HIPERPARÁMETROS CLAVE
    learning_rate      cuánto aporta cada árbol. Bajo (0.01-0.1) = más preciso pero
                       necesita más árboles. Es el más importante junto con max_iter.
    max_iter           nº máximo de árboles (con early_stopping para antes si no mejora).
    max_leaf_nodes     tamaño de cada árbol (hojas). Más = árboles más complejos.
    max_depth          alternativa para limitar el tamaño de cada árbol.
    min_samples_leaf   mínimo de filas por hoja. Subirlo evita sobreajuste.
    l2_regularization  penalización que suaviza el modelo.

PROBARLO (desde la raíz del repo):
    python -m modelos.clasificacion.gradient_boost
"""

from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier

NOMBRE = "gradient_boost"
TIPO = "clasificacion"

MODELO = HistGradientBoostingClassifier(early_stopping="auto", random_state=42)

GRID = {
    "modelo__learning_rate": loguniform(0.01, 0.3),
    "modelo__max_iter": randint(100, 800),
    "modelo__max_leaf_nodes": randint(8, 64),
    "modelo__max_depth": [None, 3, 5, 8],
    "modelo__min_samples_leaf": randint(5, 50),
    "modelo__l2_regularization": loguniform(1e-4, 10),
    "modelo__class_weight": [None, "balanced"],
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    from sklearn.datasets import load_breast_cancer

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_clasificacion
    from modelos.preprocesado import dividir

    df = load_breast_cancer(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_clasificacion(base, X_test, y_test)
    print(f"Árboles usados: {base.named_steps['modelo'].n_iter_}")

    print("\n--- Efecto del learning_rate (sin parada temprana, 300 árboles) ---")
    for lr in [0.01, 0.1, 0.5]:
        inicio = time.perf_counter()
        m = entrenar(MODELO, X_train, y_train, learning_rate=lr, max_iter=300, early_stopping=False)
        print(f"  lr={lr:<5} train={m.score(X_train, y_train):.4f}  test={m.score(X_test, y_test):.4f}"
              f"  ({time.perf_counter() - inicio:.1f}s)")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=15, cv=3)
    evaluar_clasificacion(busqueda.best_estimator_, X_test, y_test, verbose=False)