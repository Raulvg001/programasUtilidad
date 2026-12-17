"""
XGBOOST (clasificación) - librería xgboost
==========================================

QUÉ ES
    Gradient boosting (árboles que se construyen uno tras otro corrigiendo los
    errores de los anteriores) con una implementación muy optimizada y varias
    mejoras: regularización L1/L2 en las hojas, submuestreo de filas y columnas
    y manejo nativo de nulos. Ha ganado gran parte de las competiciones de
    Kaggle con datos tabulares.

    NOTA: XGBoost solo acepta clases numéricas 0, 1, 2... Este fichero lo
    envuelve en XGBClassifierTexto, que codifica las etiquetas por dentro, así
    que puedes usar 'si'/'no' o cualquier texto como en sklearn.

CUÁNDO USARLO
    - Datos tabulares cuando buscas el máximo rendimiento.
    - Comparar contra el gradient_boost de sklearn y LightGBM: a veces gana uno, a veces otro.
    - Datasets grandes (admite GPU con device='cuda').

VENTAJAS
    + Muy preciso y con muchas opciones de regularización.
    + Maneja nulos sin imputar. No necesita escalar.
    + Muy usado: mucha documentación y ejemplos.

INCONVENIENTES
    - MODELO usa n_jobs=1 a propósito para no saturar la CPU dentro de optimizar()
      y comparar_modelos(). Para un solo modelo grande: entrenar(MODELO, X, y, n_jobs=-1).
    - Muchos hiperparámetros; los valores por defecto sobreajustan con facilidad.
    - Librería externa: pip install xgboost.
    - Menos interpretable.

HIPERPARÁMETROS CLAVE
    n_estimators       nº de árboles.
    learning_rate      cuánto aporta cada árbol (0.01-0.3). Bajo + más árboles = mejor y más lento.
    max_depth          profundidad de cada árbol (3-10). El control principal de complejidad.
    min_child_weight   "peso" mínimo por hoja. Subirlo = árboles más conservadores.
    subsample          fracción de filas por árbol (0.5-1). Menos de 1 reduce sobreajuste.
    colsample_bytree   fracción de columnas por árbol (0.5-1).
    gamma              mejora mínima para hacer un corte. Más alto = menos cortes.
    reg_alpha/lambda   regularización L1 / L2 de los pesos de las hojas.
    scale_pos_weight   para clases desequilibradas (binario): nº negativos / nº positivos.

PROBARLO (desde la raíz del repo):
    pip install xgboost
    python -m modelos.clasificacion.xgb
"""

import numpy as np
from scipy.stats import loguniform, randint, uniform
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

NOMBRE = "xgboost"
TIPO = "clasificacion"


class XGBClassifierTexto(XGBClassifier):
    """XGBClassifier que acepta etiquetas de cualquier tipo (texto, bool...), como los de sklearn."""

    def fit(self, X, y, **kwargs):
        self._codificador = LabelEncoder().fit(y)
        self._codificado = False
        super().fit(X, self._codificador.transform(y), **kwargs)
        self._codificado = True
        return self

    def predict(self, X, **kwargs):
        pred = np.asarray(super().predict(X, **kwargs)).astype(int)
        return self._codificador.inverse_transform(pred)

    @property
    def classes_(self):
        if getattr(self, "_codificado", False):
            return self._codificador.classes_
        return np.arange(self.n_classes_)


MODELO = XGBClassifierTexto(
    n_estimators=300, learning_rate=0.1, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,
    n_jobs=1,          # 1 hilo: optimizar()/comparar_modelos() ya paralelizan por procesos
    random_state=42, verbosity=0,
)

GRID = {
    "modelo__n_estimators": randint(100, 800),
    "modelo__learning_rate": loguniform(0.01, 0.3),
    "modelo__max_depth": randint(2, 10),
    "modelo__min_child_weight": randint(1, 10),
    "modelo__subsample": uniform(0.5, 0.5),          # 0.5 - 1.0
    "modelo__colsample_bytree": uniform(0.5, 0.5),   # 0.5 - 1.0
    "modelo__gamma": loguniform(1e-3, 5),
    "modelo__reg_alpha": loguniform(1e-4, 10),
    "modelo__reg_lambda": loguniform(1e-2, 10),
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
    df["target"] = df["target"].map({0: "maligno", 1: "benigno"})   # etiquetas de texto
    X_train, X_test, y_train, y_test = dividir(df, "target")

    print("\n--- Con parámetros por defecto (etiquetas de texto) ---")
    base = entrenar(MODELO, X_train, y_train)
    evaluar_clasificacion(base, X_test, y_test)
    print("Predicciones:", base.predict(X_test.head(3)))

    print("\n--- Optimizando hiperparámetros ---")
    busqueda = optimizar(MODELO, X_train, y_train, grid=GRID, n_iter=15, cv=3)
    evaluar_clasificacion(busqueda.best_estimator_, X_test, y_test, verbose=False)

    print("\n--- Variables más importantes (ganancia media de sus cortes) ---")
    pipe = busqueda.best_estimator_
    imp = pd.Series(pipe.named_steps["modelo"].feature_importances_,
                    index=pipe.named_steps["prep"].get_feature_names_out())
    print(imp.sort_values(ascending=False).head(5).round(3))