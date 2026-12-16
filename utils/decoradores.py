"""Decoradores de uso común: medir tiempo, reintentar, capturar errores, loguear llamadas."""

import functools
import logging
import time
from typing import Any, Callable

_log = logging.getLogger("decoradores")


def timer(func: Callable) -> Callable:
    """
    Muestra cuánto tarda la función.

    @timer
    def proceso(): ...
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        inicio = time.perf_counter()
        resultado = func(*args, **kwargs)
        duracion = time.perf_counter() - inicio
        print(f"[timer] {func.__name__} tardó {duracion:.4f} s")
        return resultado
    return wrapper


def retry(
    intentos: int = 3,
    espera: float = 1.0,
    backoff: float = 2.0,
    excepciones: tuple[type[Exception], ...] = (Exception,),
) -> Callable:
    """
    Reintenta la función si lanza alguna de las excepciones indicadas.
    La espera se multiplica por 'backoff' en cada fallo (1s, 2s, 4s...).

    @retry(intentos=5, espera=0.5, excepciones=(ConnectionError, TimeoutError))
    def descargar(): ...
    """
    def decorador(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            pausa = espera
            for intento in range(1, intentos + 1):
                try:
                    return func(*args, **kwargs)
                except excepciones as e:
                    if intento == intentos:
                        _log.error(f"{func.__name__} falló tras {intentos} intentos: {e}")
                        raise
                    _log.warning(f"{func.__name__} intento {intento}/{intentos} falló: {e}. Reintento en {pausa:.1f}s")
                    time.sleep(pausa)
                    pausa *= backoff
        return wrapper
    return decorador


def capturar_errores(por_defecto: Any = None, mostrar: bool = True) -> Callable:
    """
    Si la función lanza una excepción, devuelve 'por_defecto' en lugar de romper.
    Úsalo cuando un fallo puntual no deba parar todo el proceso (ej. procesar muchos ficheros).

    @capturar_errores(por_defecto=[])
    def leer_algo(): ...
    """
    def decorador(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if mostrar:
                    _log.exception(f"Error en {func.__name__}: {e}")
                return por_defecto
        return wrapper
    return decorador


def log_llamada(func: Callable) -> Callable:
    """
    Loguea los argumentos con los que se llama la función y lo que devuelve.
    Útil para depurar.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        _log.info(f"→ {func.__name__}(args={args}, kwargs={kwargs})")
        resultado = func(*args, **kwargs)
        _log.info(f"← {func.__name__} devolvió {resultado!r}")
        return resultado
    return wrapper