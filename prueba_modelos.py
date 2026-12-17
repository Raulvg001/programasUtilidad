"""
Prueba del paquete modelos/

Ejecútalo desde la raíz del repo:
    python prueba_modelos.py

Usa datasets que trae scikit-learn (no descarga nada) y uno inventado con
texto y nulos para comprobar el preprocesado. Los gráficos se guardan en
tmp_prueba_modelos/ sin abrir ventanas. Tarda alrededor de un minuto.
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # no abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.ensemble import ExtraTreesClassifier

from modelos.preprocesado import tipo_problema, dividir, crear_preprocesador
from modelos.catalogo import modelos_clasificacion, modelos_regresion, obtener_grid
from modelos.entrenamiento import entrenar, comparar_modelos, optimizar
from modelos.evaluacion import (
    evaluar_clasificacion, evaluar_regresion, importancia_variables,
    plot_matriz_confusion, plot_curva_roc, plot_real_vs_pred, plot_importancia,
)
from modelos.persistencia import guardar_modelo, cargar_modelo

TMP = Path("tmp_prueba_modelos")


def titulo(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ===========================================================================
# 1. PREPROCESADO
# ===========================================================================

# tipo_problema(y, max_clases=20) -> 'clasificacion' | 'regresion'
#   Texto/bool/categoría -> clasificación. Enteros con pocos valores -> clasificación.
#   Decimales o enteros con muchos valores -> regresión.
titulo("1.1 tipo_problema")
assert tipo_problema(pd.Series(["si", "no", "si"])) == "clasificacion"
assert tipo_problema(pd.Series([0, 1, 1, 0])) == "clasificacion"
assert tipo_problema(pd.Series([1.5, 2.3, 8.1])) == "regresion"
assert tipo_problema(pd.Series(range(100))) == "regresion"
print("OK")

# Dataset inventado con lo que da guerra: texto, nulos y una categoría nueva en test
rng = np.random.default_rng(0)
n = 400
mixto = pd.DataFrame({
    "edad": rng.integers(18, 70, n).astype(float),
    "ingresos": rng.normal(30_000, 8_000, n),
    "ciudad": rng.choice(["Madrid", "Sevilla", "Bilbao"], n),
    "contrato": rng.choice(["fijo", "temporal", None], n),
})
mixto.loc[rng.choice(n, 40, replace=False), "edad"] = np.nan
mixto["compra"] = ((mixto["ingresos"] > 30_000) & (mixto["ciudad"] != "Bilbao")).map({True: "si", False: "no"})

# dividir(df, objetivo, test_size=0.2, estratificar=None, random_state=42)
#   Separa X / y y hace train/test. En clasificación estratifica solo para que
#   las clases mantengan la misma proporción en train y test.
titulo("1.2 dividir")
X_train, X_test, y_train, y_test = dividir(mixto, "compra")
print(f"train: {X_train.shape}  test: {X_test.shape}")
assert len(X_train) == 320 and len(X_test) == 80
assert "compra" not in X_train.columns
assert abs(y_train.value_counts(normalize=True)["si"] - y_test.value_counts(normalize=True)["si"]) < 0.02

# crear_preprocesador(X, escalar=True, max_categorias=50) -> ColumnTransformer
#   Detecta qué columnas son numéricas y cuáles de texto y aplica a cada una lo suyo:
#   numéricas: mediana para nulos + escalado | texto: moda para nulos + one-hot
titulo("1.3 crear_preprocesador")
prep = crear_preprocesador(X_train)
Xt = prep.fit_transform(X_train)
print("Columnas generadas:", list(prep.get_feature_names_out()))
assert not np.isnan(Xt).any()                                  # sin nulos
X_raro = X_test.copy()
X_raro.iloc[0, X_raro.columns.get_loc("ciudad")] = "Valencia"  # categoría que no vio en train
prep.transform(X_raro)                                          # no rompe
print("Nulos rellenados y categoría nueva ignorada OK")


# ===========================================================================
# 2. CATÁLOGO
# ===========================================================================

# modelos_clasificacion() / modelos_regresion() -> dict {nombre: estimador}
# obtener_grid(tipo, nombre) -> dict con los rangos de hiperparámetros a probar
titulo("2. catalogo")
print("Clasificación:", list(modelos_clasificacion()))
print("Regresión:    ", list(modelos_regresion()))
print("Grid random_forest:", list(obtener_grid("clasificacion", "random_forest")))
assert "random_forest" in modelos_clasificacion() and "ridge" in modelos_regresion()


# ===========================================================================
# 3. CLASIFICACIÓN BINARIA (cáncer de mama: maligno / benigno)
# ===========================================================================
cancer = load_breast_cancer(as_frame=True).frame
X_train, X_test, y_train, y_test = dividir(cancer, "target")

# comparar_modelos(X, y, tipo=None, modelos=None, cv=5, ...) -> DataFrame
#   Validación cruzada de todos los modelos del catálogo (o los que indiques)
#   con las mismas particiones. Tabla ordenada de mejor a peor.
titulo("3.1 comparar_modelos (clasificación)")
tabla = comparar_modelos(X_train, y_train, cv=3)
print(tabla[["accuracy", "f1_weighted", "f1_weighted_std", "segundos"]])
assert len(tabla) == len(modelos_clasificacion())
assert tabla["accuracy"].iloc[0] > 0.9

# entrenar(modelo, X, y, tipo=None, **params) -> Pipeline entrenado
#   modelo: nombre del catálogo o cualquier estimador de sklearn.
#   **params cambian hiperparámetros del modelo.
titulo("3.2 entrenar")
rf = entrenar("random_forest", X_train, y_train, n_estimators=200)
propio = entrenar(ExtraTreesClassifier(random_state=0), X_train, y_train)  # modelo fuera del catálogo
assert rf.named_steps["modelo"].n_estimators == 200
print("Predicciones:", rf.predict(X_test.head()))

# evaluar_clasificacion(modelo, X_test, y_test) -> dict
#   Informe por clase + accuracy, precision, recall, f1 y ROC AUC.
titulo("3.3 evaluar_clasificacion")
m = evaluar_clasificacion(rf, X_test, y_test)
assert m["accuracy"] > 0.9 and m["roc_auc"] > 0.95

# plot_matriz_confusion / plot_curva_roc (ROC solo binaria; admite varios modelos)
plt.close(plot_matriz_confusion(rf, X_test, y_test, ruta=TMP / "confusion.png", mostrar=False))
plt.close(plot_matriz_confusion(rf, X_test, y_test, normalizar=True, ruta=TMP / "confusion_pct.png", mostrar=False))
plt.close(plot_curva_roc({"Random forest": rf, "Extra trees": propio}, X_test, y_test,
                         ruta=TMP / "roc.png", mostrar=False))
assert (TMP / "roc.png").exists()

# importancia_variables(modelo, X_test, y_test) -> DataFrame
#   Por permutación: cuánto baja el rendimiento si desordenas cada columna.
titulo("3.4 importancia_variables")
imp = importancia_variables(rf, X_test, y_test, n_repeats=5)
print(imp.head())
plt.close(plot_importancia(imp, ruta=TMP / "importancia.png", mostrar=False))
assert len(imp) == X_test.shape[1]

# optimizar(modelo, X, y, n_iter=30, cv=5, ...) -> RandomizedSearchCV entrenado
#   Prueba n_iter combinaciones aleatorias de la rejilla del catálogo.
#   .best_estimator_ es el pipeline final listo para predecir.
titulo("3.5 optimizar")
busq = optimizar("logistica", X_train, y_train, n_iter=8, cv=3)
mejor = busq.best_estimator_
evaluar_clasificacion(mejor, X_test, y_test, verbose=False)
assert "modelo__C" in busq.best_params_


# ===========================================================================
# 4. CLASIFICACIÓN MULTICLASE (iris) y DATOS MIXTOS
# ===========================================================================
titulo("4. multiclase y datos mixtos")
iris = load_iris(as_frame=True).frame
X_tr, X_te, y_tr, y_te = dividir(iris, "target")
svm = entrenar("svm", X_tr, y_tr)
assert evaluar_clasificacion(svm, X_te, y_te, verbose=False)["accuracy"] > 0.85

# SVM binario: sin predict_proba, el ROC AUC sale de decision_function
c = load_breast_cancer(as_frame=True).frame
a, b, ya, yb = dividir(c, "target")
assert "roc_auc" in evaluar_clasificacion(entrenar("svm", a, ya), b, yb, verbose=False)

X_tr, X_te, y_tr, y_te = dividir(mixto, "compra")
gb = entrenar("gradient_boost", X_tr, y_tr)
res = evaluar_clasificacion(gb, X_te, y_te, verbose=False)
print(f"Iris SVM OK | mixto (texto + nulos) accuracy={res['accuracy']:.3f}")


# ===========================================================================
# 5. REGRESIÓN (diabetes: progresión de la enfermedad)
# ===========================================================================
diab = load_diabetes(as_frame=True).frame
X_train, X_test, y_train, y_test = dividir(diab, "target")

titulo("5.1 comparar_modelos (regresión)")
tabla_r = comparar_modelos(X_train, y_train, cv=3)
print(tabla_r[["r2", "mae", "rmse", "segundos"]])
assert (tabla_r["rmse"] > 0).all()                       # errores en positivo
assert tabla_r["rmse"].is_monotonic_increasing          # ordenada de mejor a peor

# evaluar_regresion(modelo, X_test, y_test) -> dict con MAE, RMSE, R², MAPE
titulo("5.2 evaluar_regresion + optimizar")
ridge = optimizar("ridge", X_train, y_train, n_iter=10, cv=3).best_estimator_
mr = evaluar_regresion(ridge, X_test, y_test)
assert mr["r2"] > 0.3

# plot_real_vs_pred: diagonal = predicción perfecta; residuos sin patrón = bien
plt.close(plot_real_vs_pred(ridge, X_test, y_test, ruta=TMP / "real_vs_pred.png", mostrar=False))

lineal = optimizar("lineal", X_train, y_train, cv=3, verbose=False)  # sin hiperparámetros: no rompe
print("Lineal (sin grid) OK")


# ===========================================================================
# 6. GUARDAR Y CARGAR
# ===========================================================================

# guardar_modelo(modelo, ruta, metricas=None, **info) -> Path
#   Guarda el pipeline completo (preprocesado incluido) + fecha, versión de sklearn,
#   métricas y lo que quieras (columnas, descripción...).
# cargar_modelo(ruta, solo_modelo=True)
#   Devuelve el pipeline listo para predecir con datos "en bruto".
titulo("6. guardar / cargar")
ruta = guardar_modelo(ridge, TMP / "ridge_diabetes.joblib", metricas=mr,
                      columnas=list(X_train.columns), descripcion="Ridge diabetes")
cargado = cargar_modelo(ruta)
assert np.allclose(cargado.predict(X_test), ridge.predict(X_test))
paquete = cargar_modelo(ruta, solo_modelo=False)
print("Metadatos:", {k: v for k, v in paquete.items() if k != "modelo"})
assert paquete["info"]["descripcion"] == "Ridge diabetes"


shutil.rmtree(TMP)
titulo("TODAS LAS PRUEBAS DE modelos/ PASARON ✔")