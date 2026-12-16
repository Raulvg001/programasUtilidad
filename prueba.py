"""
Prueba de utils/graficos.py

Ejecútalo desde la raíz del repo:
    python prueba_graficos.py

Genera cada gráfico SIN abrir ventanas (mostrar=False) y lo guarda como PNG en
la carpeta tmp_prueba_graficos/. Al final abre esa carpeta y mira las imágenes.
Si quieres verlos en pantalla uno a uno, cambia MOSTRAR a True.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.graficos import (
    estilo, guardar_figura,
    histograma, boxplot, barras,
    dispersion, lineas, heatmap_correlacion, mapa_nulos,
    histogramas, boxplots,
)

MOSTRAR = False
TMP = Path("tmp_prueba_graficos")


def comprobar(nombre: str, resultado) -> None:
    """Verifica que la función devolvió (fig, ax) y que el PNG existe y no está vacío."""
    fig, ax = resultado
    ruta = TMP / f"{nombre}.png"
    assert isinstance(fig, plt.Figure), f"{nombre}: no devolvió una Figure"
    assert ax is not None, f"{nombre}: no devolvió ax"
    assert ruta.exists() and ruta.stat().st_size > 1000, f"{nombre}: PNG no generado"
    print(f"OK  {nombre:25} -> {ruta}")
    plt.close(fig)   # libera memoria


# Datos de ejemplo: 300 "clientes" con edad, ingresos (relacionados con la edad),
# gasto, ciudad, segmento y algunos nulos y outliers metidos a propósito.
rng = np.random.default_rng(42)
n = 300
df = pd.DataFrame({
    "edad": rng.integers(18, 70, n),
    "ciudad": rng.choice(["Madrid", "Barcelona", "Sevilla", "Valencia", "Bilbao"], n, p=[.4, .25, .15, .12, .08]),
    "segmento": rng.choice(["A", "B", "C"], n),
})
df["ingresos"] = 15_000 + df["edad"] * 600 + rng.normal(0, 5_000, n)
df["gasto"] = df["ingresos"] * 0.3 + rng.normal(0, 2_000, n)
df.loc[rng.choice(n, 5, replace=False), "gasto"] = 80_000             # outliers
df.loc[rng.choice(n, 30, replace=False), "ingresos"] = np.nan          # nulos

# Serie temporal para el gráfico de líneas
fechas = pd.date_range("2026-01-01", periods=12, freq="MS")
ventas = pd.DataFrame({
    "mes": fechas,
    "online": np.linspace(100, 220, 12) + rng.normal(0, 10, 12),
    "tienda": np.linspace(180, 150, 12) + rng.normal(0, 10, 12),
})


# estilo(tema="whitegrid", contexto="notebook", escala=1.0)
#   Fija el estilo de seaborn para todos los gráficos siguientes.
#   contexto: "paper" < "notebook" < "talk" < "poster" (tamaño de letras y líneas)
estilo()


# histograma(serie, bins=30, kde=True, media=True, ...)
#   Distribución de una variable numérica. kde=True dibuja la curva de densidad;
#   media=True añade línea roja (media) y verde (mediana). Si están muy
#   separadas, la distribución está sesgada.
comprobar("histograma", histograma(df["edad"], ruta=TMP / "histograma.png", mostrar=MOSTRAR))


# boxplot(df, y, x=None, ...)
#   Caja con mediana, cuartiles y outliers (los puntos sueltos).
#   Con x=categoría dibuja una caja por grupo para compararlos.
comprobar("boxplot", boxplot(df, y="gasto", ruta=TMP / "boxplot.png", mostrar=MOSTRAR))
comprobar("boxplot_por_grupo", boxplot(df, y="gasto", x="segmento", ruta=TMP / "boxplot_por_grupo.png", mostrar=MOSTRAR))


# barras(serie, top=15, horizontal=False, porcentaje=False, ...)
#   Hace el value_counts y pinta las barras con el número encima.
#   porcentaje=True muestra % en vez de conteos. horizontal=True para etiquetas largas.
comprobar("barras", barras(df["ciudad"], ruta=TMP / "barras.png", mostrar=MOSTRAR))
comprobar("barras_h_pct", barras(df["ciudad"], horizontal=True, porcentaje=True,
                                 ruta=TMP / "barras_h_pct.png", mostrar=MOSTRAR))


# dispersion(df, x, y, hue=None, tendencia=False, ...)
#   Scatter para ver la relación entre dos numéricas. hue colorea por categoría.
#   tendencia=True añade la recta de regresión con su intervalo de confianza.
comprobar("dispersion", dispersion(df, x="edad", y="ingresos", hue="segmento", tendencia=True,
                                   ruta=TMP / "dispersion.png", mostrar=MOSTRAR))


# lineas(df, x, y, marcadores=False, ...)
#   Evolución de una o varias columnas (y puede ser 'col' o ['col1', 'col2']).
comprobar("lineas", lineas(ventas, x="mes", y=["online", "tienda"], marcadores=True,
                           titulo="Ventas mensuales", ylabel="Unidades",
                           ruta=TMP / "lineas.png", mostrar=MOSTRAR))


# heatmap_correlacion(df, metodo="pearson", triangular=True, ...)
#   Correlaciones entre todas las numéricas (de -1 a 1). Rojo = positiva, azul = negativa.
#   'spearman' es mejor si hay outliers o relaciones no lineales.
comprobar("heatmap_correlacion", heatmap_correlacion(df, ruta=TMP / "heatmap_correlacion.png", mostrar=MOSTRAR))


# mapa_nulos(df, ...)
#   Cada fila del df es una línea horizontal; en claro, las celdas vacías.
#   Sirve para ver si los nulos están dispersos o concentrados en un bloque.
comprobar("mapa_nulos", mapa_nulos(df, ruta=TMP / "mapa_nulos.png", mostrar=MOSTRAR))


# histogramas(df, columnas=3, ...)  /  boxplots(df, columnas=3, ...)
#   Una rejilla con un gráfico por cada columna numérica. Devuelven (fig, axes),
#   donde axes es un array con un eje por gráfico.
fig, axes = histogramas(df, ruta=TMP / "histogramas.png", mostrar=MOSTRAR)
assert sum(ax.get_visible() for ax in axes) == 3          # edad, ingresos, gasto
comprobar("histogramas", (fig, axes))

fig, axes = boxplots(df, ruta=TMP / "boxplots.png", mostrar=MOSTRAR)
comprobar("boxplots", (fig, axes))


# Uso con ax=...: combinar varias funciones en una misma figura con subplots.
#   Pasas el eje donde quieres cada gráfico y mostrar=False; al final guardas tú.
# guardar_figura(fig, ruta, dpi=150)
#   Guarda cualquier figura (png/pdf/svg según extensión) creando las carpetas.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
histograma(df["gasto"], ax=ax1, mostrar=False)
barras(df["segmento"], ax=ax2, mostrar=False)
fig.suptitle("Dos gráficos en una figura", fontweight="bold")
guardar_figura(fig, TMP / "combinado.png")
comprobar("combinado", (fig, ax1))

# Retocar después: como devuelven (fig, ax), puedes seguir modificando el gráfico
fig, ax = histograma(df["edad"], mostrar=False)
ax.set_xlim(0, 80)
ax.annotate("Aquí empieza", xy=(18, 0), xytext=(5, 5), arrowprops=dict(arrowstyle="->"))
guardar_figura(fig, TMP / "retocado.pdf")                  # también en PDF
assert (TMP / "retocado.pdf").exists()
print(f"OK  {'retocado (pdf)':25} -> {TMP / 'retocado.pdf'}")
plt.close(fig)


print(f"\nTODAS LAS PRUEBAS DE graficos.py PASARON ✔  -> revisa las imágenes en {TMP.resolve()}")