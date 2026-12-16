"""
Prueba detallada de utils/datos.py

Ejecútalo desde la raíz del repo:
    python prueba_datos.py

Cada bloque:
  1. Muestra en comentarios la firma de la función y qué hace.
  2. La ejecuta con datos de ejemplo e imprime el resultado.
  3. Comprueba con assert que el resultado es el esperado.
     Si un assert falla, el script se para y te dice en qué línea.

Al final borra la carpeta temporal que crea para las pruebas de ficheros.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from utils.datos import (
    cargar, guardar,
    info_rapida, resumen, nulos, columnas_numericas, columnas_categoricas, frecuencias,
    limpiar_columnas, eliminar_duplicados, numero_es, rellenar_nulos, eliminar_columnas_nulas,
    outliers_iqr, outliers_zscore, resumen_outliers,
    optimizar_memoria,
)

TMP = Path("tmp_prueba_datos")   # carpeta temporal para los ficheros de prueba


def titulo(texto: str) -> None:
    """Separador visual para leer mejor la salida."""
    print("\n" + "=" * 70)
    print(texto)
    print("=" * 70)


# DataFrame de ejemplo con los problemas típicos:
#   - nombres de columna feos (espacios, mayúsculas, tildes, CamelCase)
#   - filas duplicadas
#   - nulos en texto y en números
#   - importes como texto en formato español
#   - un outlier claro en la edad (200)
#   - una columna casi vacía
df_original = pd.DataFrame({
    "Nombre Cliente": ["Ana", "Luis", "Ana", None, "Eva", "Ana", "Luis", "Marta"],
    "Edad":           [30,    np.nan, 30,   45,   41,    33,    200,    28],
    "Importe Total":  ["1.234,56", "10,5", "1.234,56", "3", "7,25 €", "99.999,00", "15", "abc"],
    "CiudadOrigen":   ["Madrid", "Sevilla", "Madrid", "Madrid", "Bilbao", "Madrid", "Sevilla", "Madrid"],
    "Comentario":     [None, None, None, None, None, "ok", None, None],
})
print("DataFrame original:")
print(df_original)


# ===========================================================================
# 1. LIMPIEZA DE NOMBRES DE COLUMNA
# ===========================================================================

# limpiar_columnas(df) -> DataFrame
#   Pasa todos los nombres de columna a snake_case, sin tildes ni símbolos.
#   'Nombre Cliente' -> 'nombre_cliente' | 'CiudadOrigen' -> 'ciudad_origen'
#   Devuelve una COPIA (no modifica el df original).
titulo("1. limpiar_columnas")
df = limpiar_columnas(df_original)
print(list(df.columns))
assert list(df.columns) == ["nombre_cliente", "edad", "importe_total", "ciudad_origen", "comentario"]
assert "Nombre Cliente" in df_original.columns          # el original no se ha tocado


# ===========================================================================
# 2. EXPLORACIÓN
# ===========================================================================

# info_rapida(df) -> None (solo imprime)
#   Muestra en 3 líneas: filas, columnas, memoria, nº de filas duplicadas
#   y nº/% de celdas nulas. Es lo primero que conviene mirar en un dataset nuevo.
titulo("2.1 info_rapida")
info_rapida(df)

# resumen(df) -> DataFrame
#   Una fila por columna con: tipo, nulos, %nulos, nº de valores únicos y un ejemplo
#   no nulo. Viene a ser un df.info() más completo y en formato tabla.
titulo("2.2 resumen")
r = resumen(df)
print(r)
assert r.loc["comentario", "nulos"] == 7
assert r.loc["ciudad_origen", "unicos"] == 3
assert r.loc["nombre_cliente", "ejemplo"] == "Ana"

# nulos(df, solo_con_nulos=True) -> DataFrame
#   Recuento y % de nulos por columna, ordenado de más a menos.
#   Con solo_con_nulos=True oculta las columnas sin nulos.
titulo("2.3 nulos")
n = nulos(df)
print(n)
assert n.index[0] == "comentario"                        # la que más nulos tiene, la primera
assert "ciudad_origen" not in n.index                    # no tiene nulos -> no sale
assert len(nulos(df, solo_con_nulos=False)) == df.shape[1]  # con False salen todas

# columnas_numericas(df) -> list[str]
# columnas_categoricas(df) -> list[str]
#   Devuelven los nombres de las columnas numéricas / de texto-categoría-bool.
#   Sirven para aplicar algo solo a un tipo de columna.
titulo("2.4 columnas_numericas / columnas_categoricas")
print("Numéricas:  ", columnas_numericas(df))
print("Categóricas:", columnas_categoricas(df))
assert columnas_numericas(df) == ["edad"]                # importe todavía es texto
assert "ciudad_origen" in columnas_categoricas(df)

# frecuencias(serie, top=10) -> DataFrame
#   value_counts con columna de porcentaje. Incluye los nulos (NaN) como un valor más.
titulo("2.5 frecuencias")
f = frecuencias(df["ciudad_origen"])
print(f)
assert f.loc["Madrid", "n"] == 5
assert f.loc["Madrid", "%"] == 62.5
assert len(frecuencias(df["ciudad_origen"], top=2)) == 2


# ===========================================================================
# 3. LIMPIEZA DE DATOS
# ===========================================================================

# eliminar_duplicados(df, subset=None, verbose=True) -> DataFrame
#   Quita las filas repetidas y reinicia el índice (0, 1, 2...).
#   subset=[...] -> solo mira esas columnas para decidir si una fila está repetida.
titulo("3.1 eliminar_duplicados")
df = eliminar_duplicados(df)                             # fila 0 y 2 son idénticas
assert len(df) == 7
assert list(df.index) == list(range(7))                  # índice reiniciado

por_nombre = eliminar_duplicados(df, subset=["nombre_cliente"])
print(por_nombre[["nombre_cliente"]])
assert len(por_nombre) == 5                              # Ana, Luis, None, Eva, Marta

# numero_es(serie) -> Series (float)
#   Convierte textos en formato español a número:
#   '1.234,56' -> 1234.56 | '7,25 €' -> 7.25 | '99.999,00' -> 99999.0
#   Lo que no se puede convertir ('abc') se queda en NaN.
#   OJO: '1.5' lo interpreta como 15 (el punto es de miles en formato español).
titulo("3.2 numero_es")
df["importe_total"] = numero_es(df["importe_total"])
print(df["importe_total"])
assert df["importe_total"].iloc[:6].tolist() == [1234.56, 10.5, 3.0, 7.25, 99999.0, 15.0]
assert pd.isna(df["importe_total"].iloc[6])             # 'abc' -> NaN
assert "importe_total" in columnas_numericas(df)         # ahora sí es numérica

# eliminar_columnas_nulas(df, umbral=0.5, verbose=True) -> DataFrame
#   Quita las columnas con más de 'umbral' (de 0 a 1) de nulos.
#   umbral=0.5 -> fuera las que tengan más del 50% vacío.
titulo("3.3 eliminar_columnas_nulas")
df = eliminar_columnas_nulas(df, umbral=0.5)
assert "comentario" not in df.columns                    # 6/7 nulos -> eliminada
assert "edad" in df.columns                              # 1/7 nulos -> se queda

# rellenar_nulos(df, num="median", cat="moda") -> DataFrame
#   Rellena los nulos:
#     numéricas:   "median" (mediana), "mean" (media) o un valor fijo (ej. 0)
#     categóricas: "moda" (el valor más frecuente) o un texto fijo (ej. "desconocido")
#   Devuelve una copia, el df de entrada no cambia.
titulo("3.4 rellenar_nulos")
print("Antes:\n", df)

con_mediana = rellenar_nulos(df)
print("\nCon mediana + moda:\n", con_mediana)
assert con_mediana.isna().sum().sum() == 0
assert con_mediana.loc[1, "edad"] == df["edad"].median()          # Luis tenía edad NaN
assert con_mediana.loc[2, "nombre_cliente"] == "Ana"              # moda de nombre

con_media = rellenar_nulos(df, num="mean")
assert con_media.loc[1, "edad"] == df["edad"].mean()

con_fijos = rellenar_nulos(df, num=0, cat="desconocido")
assert con_fijos.loc[1, "edad"] == 0
assert con_fijos.loc[2, "nombre_cliente"] == "desconocido"

assert df.isna().sum().sum() > 0                          # el df original sigue con nulos
df = con_mediana


# ===========================================================================
# 4. OUTLIERS
# ===========================================================================

# outliers_iqr(serie, k=1.5) -> Series[bool]
#   True en los valores fuera de [Q1 - k*IQR, Q3 + k*IQR] (lo que marca un boxplot).
#   k=1.5 es lo estándar; k=3 solo marca los extremos de verdad.
#   Se usa como filtro: df[outliers_iqr(df["col"])] o df[~outliers_iqr(df["col"])]
titulo("4.1 outliers_iqr")
mask = outliers_iqr(df["edad"])
print(df[mask])
assert mask.sum() == 1
assert df.loc[mask, "edad"].iloc[0] == 200
print("Sin outliers:", len(df[~mask]), "filas")

# outliers_zscore(serie, umbral=3.0) -> Series[bool]
#   True si el valor está a más de 'umbral' desviaciones típicas de la media.
#   Funciona mejor con distribuciones normales y muchos datos; con pocos datos
#   el propio outlier infla la desviación y cuesta detectarlo (por eso aquí umbral=2).
titulo("4.2 outliers_zscore")
mask_z = outliers_zscore(df["edad"], umbral=2)
print(df[mask_z])
assert mask_z.sum() == 1
assert outliers_zscore(df["edad"]).sum() == 0              # con 3 no lo detecta (pocos datos)

# resumen_outliers(df, k=1.5) -> DataFrame
#   Para cada columna numérica: cuántos outliers (por IQR) tiene y qué %.
titulo("4.3 resumen_outliers")
ro = resumen_outliers(df)
print(ro)
assert ro.loc["edad", "outliers"] == 1
assert ro.loc["importe_total", "outliers"] == 1           # el 99999


# ===========================================================================
# 5. MEMORIA
# ===========================================================================

# optimizar_memoria(df, umbral_categoria=0.5, verbose=True) -> DataFrame
#   - Reduce los numéricos al tipo más pequeño que les cabe (int64 -> int8, float64 -> float32)
#   - Pasa a 'category' las columnas de texto con pocos valores distintos
#     (únicos / filas < umbral_categoria). Ahorra mucha RAM en datasets grandes.
titulo("5. optimizar_memoria")
grande = pd.DataFrame({
    "id": np.arange(100_000),                                   # int64
    "valor": np.random.rand(100_000),                           # float64
    "ciudad": np.random.choice(["Madrid", "Sevilla", "Bilbao"], 100_000),
})
print("Tipos antes:  ", dict(grande.dtypes.astype(str)))
opt = optimizar_memoria(grande)
print("Tipos después:", dict(opt.dtypes.astype(str)))
assert opt["id"].dtype == "int32"                    # 0..99999 no cabe en int16, sí en int32
assert opt["valor"].dtype == "float32"
assert str(opt["ciudad"].dtype) == "category"
assert opt.memory_usage(deep=True).sum() < grande.memory_usage(deep=True).sum()


# ===========================================================================
# 6. CARGA Y GUARDADO
# ===========================================================================

# guardar(df, ruta, **kwargs) -> Path
#   Guarda según la extensión (.csv .xlsx .parquet .json .pkl).
#   Crea las carpetas que falten. En csv/xlsx no guarda el índice.
#   El CSV va en utf-8-sig para que Excel lea bien las tildes.
#   Cualquier argumento extra se pasa a la función de pandas (ej. sep=";").
#
# cargar(ruta, **kwargs) -> DataFrame
#   Lee según la extensión. En CSV:
#     - detecta solo el separador (',', ';', tab...)
#     - prueba utf-8 y, si falla, latin-1 (típico de ficheros exportados de Excel en Windows)
titulo("6. guardar / cargar")

for ext in [".csv", ".xlsx", ".parquet", ".json", ".pkl"]:
    ruta = guardar(df, TMP / "sub" / f"datos{ext}")       # 'sub' no existe -> la crea
    leido = cargar(ruta)
    print(f"{ext:9} -> {ruta}  ({len(leido)} filas, columnas: {list(leido.columns)})")
    assert ruta.exists()
    assert leido.shape == df.shape, f"{ext}: shape distinto"
    assert list(leido.columns) == list(df.columns), f"{ext}: columnas distintas"

# CSV con ';' -> el separador se detecta solo
guardar(df, TMP / "punto_y_coma.csv", sep=";")
assert cargar(TMP / "punto_y_coma.csv").shape == df.shape
print("CSV con ';' detectado OK")

# CSV en latin-1 con tildes -> el primer intento (utf-8) falla y lo lee con latin-1
(TMP / "latin1.csv").write_text("ciudad,valor\nMálaga,1\nCórdoba,2\n", encoding="latin-1")
lat = cargar(TMP / "latin1.csv")
assert lat["ciudad"].tolist() == ["Málaga", "Córdoba"]
print("CSV latin-1 leído OK:", lat["ciudad"].tolist())

# Si le indicas tú el separador y la codificación, los usa sin adivinar
assert cargar(TMP / "latin1.csv", sep=",", encoding="latin-1").shape == (2, 2)

# Extensión no soportada -> ValueError
try:
    cargar(TMP / "fichero.xyz")
    raise AssertionError("debería haber lanzado ValueError")
except ValueError as e:
    print("Extensión no soportada detectada OK:", e)


# ===========================================================================
# LIMPIEZA FINAL
# ===========================================================================
shutil.rmtree(TMP)
titulo("TODAS LAS PRUEBAS DE datos.py PASARON ✔")