"""
Plantillas de gráficos con matplotlib + seaborn.

Todas las funciones:
  - devuelven (fig, ax) para poder retocar el gráfico después
  - aceptan titulo=..., ruta=... (guarda en png/pdf/svg) y mostrar=True/False
  - aceptan ax=... para dibujar dentro de una figura con subplots ya creada
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RutaLike = str | Path


# ---------------------------------------------------------------------------
# Configuración y utilidades
# ---------------------------------------------------------------------------

def estilo(tema: str = "whitegrid", contexto: str = "notebook", escala: float = 1.0) -> None:
    """Estilo general para todos los gráficos. Llámalo una vez al principio del script/notebook."""
    sns.set_theme(style=tema, context=contexto, font_scale=escala)
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["axes.titleweight"] = "bold"


def guardar_figura(fig: plt.Figure, ruta: RutaLike, dpi: int = 150) -> Path:
    """Guarda la figura creando las carpetas que falten. El formato sale de la extensión."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=dpi, bbox_inches="tight")
    return ruta


def _preparar(ax, figsize):
    """Si no te pasan un ax, crea figura nueva; si te lo pasan, usa su figura."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _finalizar(fig, ax, titulo, xlabel, ylabel, ruta, mostrar):
    if titulo:
        ax.set_title(titulo)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    if ruta:
        guardar_figura(fig, ruta)
    if mostrar:
        plt.show()
    return fig, ax


# ---------------------------------------------------------------------------
# Una variable
# ---------------------------------------------------------------------------

def histograma(serie: pd.Series, bins: int = 30, kde: bool = True, media: bool = True,
               titulo=None, xlabel=None, ylabel="Frecuencia",
               ax=None, figsize=(10, 6), ruta=None, mostrar=True):
    """Histograma con curva de densidad opcional y línea vertical en la media y la mediana."""
    fig, ax = _preparar(ax, figsize)
    sns.histplot(serie.dropna(), bins=bins, kde=kde, ax=ax)
    if media:
        ax.axvline(serie.mean(), color="red", ls="--", label=f"Media: {serie.mean():.2f}")
        ax.axvline(serie.median(), color="green", ls=":", label=f"Mediana: {serie.median():.2f}")
        ax.legend()
    return _finalizar(fig, ax, titulo or f"Distribución de {serie.name}", xlabel, ylabel, ruta, mostrar)


def boxplot(df: pd.DataFrame, y: str, x: str | None = None,
            titulo=None, xlabel=None, ylabel=None,
            ax=None, figsize=(10, 6), ruta=None, mostrar=True):
    """Boxplot de una columna numérica, opcionalmente separado por una categórica (x)."""
    fig, ax = _preparar(ax, figsize)
    sns.boxplot(data=df, x=x, y=y, ax=ax)
    return _finalizar(fig, ax, titulo or f"{y}" + (f" por {x}" if x else ""), xlabel, ylabel, ruta, mostrar)


def barras(serie: pd.Series, top: int = 15, horizontal: bool = False, porcentaje: bool = False,
           titulo=None, xlabel=None, ylabel=None,
           ax=None, figsize=(10, 6), ruta=None, mostrar=True):
    """
    Gráfico de barras de frecuencias de una columna categórica (hace el value_counts él solo).
    Pone el valor encima de cada barra. horizontal=True va mejor con etiquetas largas.
    """
    fig, ax = _preparar(ax, figsize)
    conteo = serie.value_counts(normalize=porcentaje).head(top)
    if porcentaje:
        conteo = conteo * 100
    if horizontal:
        conteo = conteo[::-1]  # la mayor arriba
        bars = ax.barh(conteo.index.astype(str), conteo.values)
    else:
        bars = ax.bar(conteo.index.astype(str), conteo.values)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.bar_label(bars, fmt="%.1f%%" if porcentaje else "%d", padding=3)
    # hueco extra para que las etiquetas no se corten
    if horizontal:
        ax.margins(x=0.1)
    else:
        ax.margins(y=0.1)
    return _finalizar(fig, ax, titulo or f"Frecuencia de {serie.name}", xlabel, ylabel, ruta, mostrar)


# ---------------------------------------------------------------------------
# Dos o más variables
# ---------------------------------------------------------------------------

def dispersion(df: pd.DataFrame, x: str, y: str, hue: str | None = None, tendencia: bool = False,
               titulo=None, xlabel=None, ylabel=None,
               ax=None, figsize=(10, 6), ruta=None, mostrar=True):
    """Scatter de x frente a y, coloreado por 'hue'. tendencia=True añade recta de regresión."""
    fig, ax = _preparar(ax, figsize)
    sns.scatterplot(data=df, x=x, y=y, hue=hue, alpha=0.7, ax=ax)
    if tendencia:
        sns.regplot(data=df, x=x, y=y, scatter=False, color="red", ax=ax)
    return _finalizar(fig, ax, titulo or f"{y} vs {x}", xlabel, ylabel, ruta, mostrar)


def lineas(df: pd.DataFrame, x: str, y: str | list[str], marcadores: bool = False,
           titulo=None, xlabel=None, ylabel=None,
           ax=None, figsize=(12, 6), ruta=None, mostrar=True):
    """Una o varias series en líneas (típico: evolución temporal). y puede ser una columna o lista."""
    fig, ax = _preparar(ax, figsize)
    for col in [y] if isinstance(y, str) else y:
        ax.plot(df[x], df[col], marker="o" if marcadores else None, label=col)
    if not isinstance(y, str):
        ax.legend()
    fig.autofmt_xdate()  # gira las fechas si x es temporal
    return _finalizar(fig, ax, titulo, xlabel, ylabel, ruta, mostrar)


def heatmap_correlacion(df: pd.DataFrame, metodo: str = "pearson", triangular: bool = True,
                        titulo=None, ax=None, figsize=(10, 8), ruta=None, mostrar=True):
    """
    Mapa de calor de correlaciones entre las columnas numéricas.
    triangular=True oculta la mitad de arriba (es simétrica).
    metodo: 'pearson' (lineal) | 'spearman' (por rangos, aguanta outliers)
    """
    fig, ax = _preparar(ax, figsize)
    corr = df.select_dtypes(include="number").corr(method=metodo)
    mascara = np.triu(np.ones_like(corr, dtype=bool), k=1) if triangular else None
    sns.heatmap(corr, mask=mascara, annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, center=0, square=True, linewidths=0.5, ax=ax)
    return _finalizar(fig, ax, titulo or f"Correlación ({metodo})", None, None, ruta, mostrar)


def mapa_nulos(df: pd.DataFrame, titulo=None, ax=None, figsize=(12, 6), ruta=None, mostrar=True):
    """Dónde están los nulos: cada fila del df es una línea horizontal, en amarillo los huecos."""
    fig, ax = _preparar(ax, figsize)
    sns.heatmap(df.isna(), cbar=False, cmap="viridis", yticklabels=False, ax=ax)
    return _finalizar(fig, ax, titulo or "Mapa de nulos", None, None, ruta, mostrar)


# ---------------------------------------------------------------------------
# Rejillas (todas las columnas de golpe)
# ---------------------------------------------------------------------------

def _rejilla(n: int, columnas: int, alto: float):
    filas = int(np.ceil(n / columnas))
    fig, axes = plt.subplots(filas, columnas, figsize=(5 * columnas, alto * filas), squeeze=False)
    axes = axes.flatten()
    for ax in axes[n:]:        # oculta los huecos sobrantes
        ax.set_visible(False)
    return fig, axes


def histogramas(df: pd.DataFrame, columnas: int = 3, bins: int = 30,
                titulo="Distribuciones", ruta=None, mostrar=True):
    """Un histograma por cada columna numérica, en rejilla. Ideal para el primer vistazo de un EDA."""
    nums = df.select_dtypes(include="number").columns
    fig, axes = _rejilla(len(nums), columnas, alto=4)
    for ax, col in zip(axes, nums):
        sns.histplot(df[col].dropna(), bins=bins, kde=True, ax=ax)
        ax.set_title(col)
    fig.suptitle(titulo, fontsize=16, fontweight="bold")
    fig.tight_layout()
    if ruta:
        guardar_figura(fig, ruta)
    if mostrar:
        plt.show()
    return fig, axes


def boxplots(df: pd.DataFrame, columnas: int = 3, titulo="Boxplots", ruta=None, mostrar=True):
    """Un boxplot por cada columna numérica, en rejilla. Para localizar outliers rápido."""
    nums = df.select_dtypes(include="number").columns
    fig, axes = _rejilla(len(nums), columnas, alto=3)
    for ax, col in zip(axes, nums):
        sns.boxplot(x=df[col], ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")
    fig.suptitle(titulo, fontsize=16, fontweight="bold")
    fig.tight_layout()
    if ruta:
        guardar_figura(fig, ruta)
    if mostrar:
        plt.show()
    return fig, axes