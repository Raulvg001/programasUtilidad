"""Logger listo para usar: consola + fichero opcional, sin duplicar mensajes."""

import logging
from pathlib import Path

FORMATO = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
FORMATO_FECHA = "%Y-%m-%d %H:%M:%S"


def get_logger(
    nombre: str = "app",
    nivel: int = logging.INFO,
    fichero: str | Path | None = None,
) -> logging.Logger:
    """
    Devuelve un logger configurado.

    Ejemplo:
        log = get_logger(__name__, fichero="logs/proceso.log")
        log.info("Arrancando")
    """
    logger = logging.getLogger(nombre)
    logger.setLevel(nivel)
    logger.propagate = False

    # Si ya tiene handlers (lo llamaste dos veces), no añadir más -> evita logs duplicados
    if logger.handlers:
        return logger

    formatter = logging.Formatter(FORMATO, FORMATO_FECHA)

    consola = logging.StreamHandler()
    consola.setFormatter(formatter)
    logger.addHandler(consola)

    if fichero:
        fichero = Path(fichero)
        fichero.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(fichero, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger