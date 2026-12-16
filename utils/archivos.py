"""Utilidades para trabajar con ficheros y carpetas."""

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

RutaLike = str | Path


# ---------------------------------------------------------------------------
# Carpetas
# ---------------------------------------------------------------------------

def crear_carpeta(ruta: RutaLike) -> Path:
    """Crea la carpeta (y sus padres) si no existe. Devuelve la ruta como Path."""
    ruta = Path(ruta)
    ruta.mkdir(parents=True, exist_ok=True)
    return ruta


def listar_archivos(carpeta: RutaLike, patron: str = "*", recursivo: bool = False) -> list[Path]:
    """Lista los ficheros de una carpeta que cumplen el patrón (ej. '*.csv')."""
    carpeta = Path(carpeta)
    buscador = carpeta.rglob if recursivo else carpeta.glob
    return sorted(p for p in buscador(patron) if p.is_file())


def vaciar_carpeta(carpeta: RutaLike) -> None:
    """Borra todo el contenido de una carpeta, pero deja la carpeta."""
    carpeta = Path(carpeta)
    for elemento in carpeta.iterdir():
        if elemento.is_dir():
            shutil.rmtree(elemento)
        else:
            elemento.unlink()


def ruta_con_fecha(ruta: RutaLike, formato: str = "%Y%m%d_%H%M%S") -> Path:
    """Añade fecha y hora al nombre: 'salida.csv' -> 'salida_20261216_094700.csv'."""
    ruta = Path(ruta)
    sello = datetime.now().strftime(formato)
    return ruta.with_name(f"{ruta.stem}_{sello}{ruta.suffix}")


# ---------------------------------------------------------------------------
# Texto plano
# ---------------------------------------------------------------------------

def leer_txt(ruta: RutaLike, encoding: str = "utf-8") -> str:
    """Devuelve el contenido completo de un fichero de texto."""
    return Path(ruta).read_text(encoding=encoding)


def leer_lineas(ruta: RutaLike, encoding: str = "utf-8", quitar_vacias: bool = True) -> list[str]:
    """Devuelve las líneas del fichero sin el salto de línea final."""
    lineas = Path(ruta).read_text(encoding=encoding).splitlines()
    return [l for l in lineas if l.strip()] if quitar_vacias else lineas


def guardar_txt(ruta: RutaLike, contenido: str, encoding: str = "utf-8", anadir: bool = False) -> Path:
    """Escribe texto en un fichero (con anadir=True añade al final). Crea las carpetas si hace falta."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    modo = "a" if anadir else "w"
    with ruta.open(modo, encoding=encoding) as f:
        f.write(contenido)
    return ruta


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def leer_json(ruta: RutaLike, encoding: str = "utf-8") -> Any:
    """Carga un JSON y lo devuelve como dict o list."""
    with Path(ruta).open(encoding=encoding) as f:
        return json.load(f)


def guardar_json(ruta: RutaLike, datos: Any, indent: int = 4, encoding: str = "utf-8") -> Path:
    """Guarda datos en JSON legible (con tildes sin escapar)."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding=encoding) as f:
        json.dump(datos, f, indent=indent, ensure_ascii=False, default=str)
    return ruta


# ---------------------------------------------------------------------------
# CSV (sin pandas)
# ---------------------------------------------------------------------------

def leer_csv(ruta: RutaLike, sep: str = ",", encoding: str = "utf-8") -> list[dict[str, str]]:
    """Lee un CSV con cabecera y devuelve una lista de diccionarios."""
    with Path(ruta).open(newline="", encoding=encoding) as f:
        return list(csv.DictReader(f, delimiter=sep))


def guardar_csv(ruta: RutaLike, filas: list[dict[str, Any]], sep: str = ",", encoding: str = "utf-8") -> Path:
    """Guarda una lista de diccionarios como CSV. La cabecera sale de las claves de la primera fila."""
    if not filas:
        raise ValueError("No hay filas que guardar")
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding=encoding) as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0].keys()), delimiter=sep)
        escritor.writeheader()
        escritor.writerows(filas)
    return ruta