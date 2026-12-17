"""
RANDOM FOREST (regresión)
=========================

QUÉ ES
    Muchos árboles de regresión, cada uno entrenado con una muestra aleatoria
    de filas y que en cada corte solo mira un subconjunto aleatorio de columnas.
    La predicción final es la media de las predicciones de todos los árboles.
    Promediar árboles distintos elimina gran parte del sobreajuste de un árbol solo.

CUÁNDO USARLO
    - Primer modelo no lineal "serio" para casi cualquier tabla.
    - Relaciones no lineales e interacciones entre variables.
    - Cuando quieres buen rendimiento sin dedicar tiempo a ajustar parámetros.

VENTAJAS
    + Funciona bien con los parámetros por defecto.
    + No necesita escalar. Aguanta outliers y variables irrelevantes.
    + Da una medida de importancia de cada variable.

INCONVENIENTES
    - No extrapola: no predice valores fuera del rango visto en train.
    - Más lento y pesado que un modelo lineal.
    - Suele quedar algo por debajo de gradient boosting en tablas grandes.

HIPERPARÁMETROS CLAVE
    n_estimators      nº de árboles. Más = más estable y más lento.
    max_depth         profundidad máxima de cada árbol. None = sin límite.
    min_samples_leaf  mínimo de filas por hoja. Subirlo suaviza las predicciones.
    max_features      fracción de columnas por corte. En regresión 1.0 (todas) es el
                      valor por defecto; bajarlo (0.3-0.5) suele ayudar.

PROBARLO (desde la raíz del repo):
    python -m modelos.regresion.random_forest
"""

from scipy.stats import randint
from sklearn.ensemble import RandomForestRegressor

NOMBRE = "random_forest"
TIPO = "regresion"

MODELO = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=42)

GRID = {
    "modelo__n_estimators": randint(100, 600),
    "modelo__max_depth": [None, 5, 10, 20, 30],
    "modelo__min_samples_leaf": randint(1, 20),
    "modelo__max_features": [1.0, 0.5, 0.3, "sqrt"],
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import pandas as pd
    from sklearn.datasets import load_diabetes

    from modelos.entrenamiento import entrenar, optimizar
    from modelos.evaluacion import evaluar_regresion
    from modelos.preprocesado import dividir

    df = load_diabetes(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_regresion(base, X_test, y_test)
    print(f"R² en train: {base.score(X_train, y_train):.4f}  (siempre alto: compara con test)")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=15, cv=3)
    evaluar_regresion(busqueda.best_estimator_, X_test, y_test)

    print("\n--- Variables más importantes (importancia propia del bosque) ---")
    pipe = busqueda.best_estimator_
    imp = pd.Series(pipe.named_steps["modelo"].feature_importances_,
                    index=pipe.named_steps["prep"].get_feature_names_out())
    print(imp.sort_values(ascending=False).head(5).round(3))