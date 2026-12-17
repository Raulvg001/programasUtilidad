"""
K VECINOS MÁS CERCANOS - KNN (clasificación)
============================================

QUÉ ES
    No "aprende" nada al entrenar: guarda todos los datos. Para predecir un
    punto nuevo busca los k puntos de entrenamiento más parecidos (más cercanos
    según una distancia) y predice la clase que más se repite entre ellos.

CUÁNDO USARLO
    - Datasets pequeños o medianos con pocas columnas.
    - Cuando la idea de "parecido" tiene sentido (puntos cercanos se comportan igual).
    - Como baseline no lineal sencillo de entender.

VENTAJAS
    + Muy intuitivo y sin suposiciones sobre la forma de los datos.
    + Capta fronteras de decisión con cualquier forma.
    + Entrenar es instantáneo.

INCONVENIENTES
    - Predecir es lento con muchos datos (compara con todas las filas).
    - Empeora mucho con muchas columnas ("maldición de la dimensionalidad").
    - NECESITA datos escalados: si no, la variable con números más grandes
      domina la distancia (el preprocesador ya escala).
    - Sensible a variables irrelevantes y a clases desequilibradas.

HIPERPARÁMETROS CLAVE
    n_neighbors   k, nº de vecinos. k pequeño = frontera muy irregular (sobreajuste);
                  k grande = más suave (puede quedarse corto). Mejor impar en binario.
    weights       'uniform' (todos votan igual) o 'distance' (los más cercanos pesan más).
    p             distancia: 1 = Manhattan, 2 = Euclídea.

PROBARLO (desde la raíz del repo):
    python -m modelos.clasificacion.knn
"""

from scipy.stats import randint
from sklearn.neighbors import KNeighborsClassifier

NOMBRE = "knn"
TIPO = "clasificacion"

MODELO = KNeighborsClassifier(n_neighbors=5)

GRID = {
    "modelo__n_neighbors": randint(1, 40),
    "modelo__weights": ["uniform", "distance"],
    "modelo__p": [1, 2],
}


# ---------------------------------------------------------------------------
# Demo: se ejecuta solo al lanzar este fichero, no al importarlo
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import cross_val_score

    from modelos.entrenamiento import crear_pipeline, entrenar, optimizar
    from modelos.evaluacion import evaluar_clasificacion
    from modelos.preprocesado import dividir

    df = load_breast_cancer(as_frame=True).frame
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_clasificacion(base, X_test, y_test)

    print("\n--- Cómo influye k (accuracy en validación cruzada) ---")
    for k in [1, 3, 5, 11, 21, 51]:
        pipe = crear_pipeline(KNeighborsClassifier(n_neighbors=k), X_train)
        print(f"  k={k:3}  {cross_val_score(pipe, X_train, y_train, cv=5).mean():.4f}")

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=15, cv=3)
    evaluar_clasificacion(busqueda.best_estimator_, X_test, y_test, verbose=False)