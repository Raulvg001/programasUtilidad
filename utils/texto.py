"""Utilidades de limpieza y extracción de texto."""

import re
import unicodedata

# ---------------------------------------------------------------------------
# Limpieza
# ---------------------------------------------------------------------------

def quitar_tildes(texto: str, mantener_enie: bool = True) -> str:
    """
    'Canción ñandú pingüino' -> 'Cancion ñandu pinguino'
    Con mantener_enie=False la ñ pasa a n.
    """
    nfd = unicodedata.normalize("NFD", texto)
    resultado = []
    for i, c in enumerate(nfd):
        if unicodedata.combining(c):
            # La ñ en NFD es 'n' + tilde combinante (U+0303)
            if mantener_enie and c == "\u0303" and i > 0 and nfd[i - 1] in "nN":
                resultado.append(c)
            continue
        resultado.append(c)
    return unicodedata.normalize("NFC", "".join(resultado))


def limpiar_espacios(texto: str) -> str:
    """Quita espacios al principio y al final, y deja un solo espacio entre palabras."""
    return re.sub(r"\s+", " ", texto).strip()


def normalizar(texto: str, tildes: bool = False) -> str:
    """
    Pasa a minúsculas, limpia los espacios y (por defecto) quita las tildes.
    Viene bien para comparar o agrupar textos escritos de formas distintas.
    '  José   PÉREZ ' -> 'jose perez'
    """
    texto = limpiar_espacios(texto).lower()
    return texto if tildes else quitar_tildes(texto)


def solo_alfanumerico(texto: str, mantener_espacios: bool = True) -> str:
    """Quita signos de puntuación y símbolos. Las letras con tilde y la ñ se mantienen."""
    patron = r"[^\w\s]" if mantener_espacios else r"[^\w]"
    return re.sub(patron, "", texto).replace("_", "")


def truncar(texto: str, max_len: int = 50, sufijo: str = "...") -> str:
    """Corta el texto a max_len caracteres contando el sufijo."""
    if len(texto) <= max_len:
        return texto
    return texto[: max_len - len(sufijo)].rstrip() + sufijo


# ---------------------------------------------------------------------------
# Conversión de formatos
# ---------------------------------------------------------------------------

def slugify(texto: str, sep: str = "-") -> str:
    """'Informe Año 2026: Ventas!' -> 'informe-ano-2026-ventas'  (útil para nombres de fichero/URL)"""
    texto = quitar_tildes(texto, mantener_enie=False).lower()
    texto = re.sub(r"[^a-z0-9]+", sep, texto)
    return texto.strip(sep)


def a_snake_case(texto: str) -> str:
    """'NombreCliente' / 'Nombre Cliente' / 'nombre-cliente' -> 'nombre_cliente'  (útil para columnas)"""
    texto = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", texto)
    return slugify(texto, sep="_")


def a_camel_case(texto: str) -> str:
    """'nombre_cliente' / 'nombre cliente' -> 'nombreCliente'"""
    partes = a_snake_case(texto).split("_")
    return partes[0] + "".join(p.capitalize() for p in partes[1:])


# ---------------------------------------------------------------------------
# Extracción con regex
# ---------------------------------------------------------------------------

PATRON_EMAIL = r"[\w.+-]+@[\w-]+\.[\w.-]+"
PATRON_URL = r"https?://[^\s<>\"')]+"


def extraer_emails(texto: str) -> list[str]:
    return re.findall(PATRON_EMAIL, texto)


def es_email_valido(email: str) -> bool:
    return re.fullmatch(PATRON_EMAIL, email.strip()) is not None


def extraer_urls(texto: str) -> list[str]:
    return re.findall(PATRON_URL, texto)


def extraer_numeros(texto: str, decimal: str = ".") -> list[float]:
    """
    Extrae los números del texto como float.
      decimal='.' (formato inglés): '1,234.56 y -3.5' -> [1234.56, -3.5]
      decimal=',' (formato español): '1.234,56 y -3,5' -> [1234.56, -3.5]
    """
    if decimal == ",":
        patron = r"-?\d+(?:\.\d{3})*(?:,\d+)?"
        return [float(m.replace(".", "").replace(",", ".")) for m in re.findall(patron, texto)]
    patron = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
    return [float(m.replace(",", "")) for m in re.findall(patron, texto)]