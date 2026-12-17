"""Guardar y cargar modelos entrenados junto con información para saber qué son."""

from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import sklearn


def guardar_modelo(modelo, ruta: str | Path, metricas: dict | None = None, **info: Any) -> Path:
    """
    Guarda el modelo (normalmente el Pipeline completo) con metadatos:
    fecha, versión de sklearn, métricas y lo que pases en **info (ej. columnas=list(X.columns)).
    Extensión recomendada: .joblib
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    paquete = {
        "modelo": modelo,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "sklearn": sklearn.__version__,
        "metricas": metricas or {},
        "info": info,
    }
    joblib.dump(paquete, ruta, compress=3)
    return ruta


def cargar_modelo(ruta: str | Path, solo_modelo: bool = True):
    """
    Carga un modelo guardado con guardar_modelo().
    solo_modelo=False devuelve el dict completo con metadatos.
    Avisa si la versión de sklearn es distinta (puede dar resultados distintos o fallar).
    """
    paquete = joblib.load(Path(ruta))
    if paquete["sklearn"] != sklearn.__version__:
        print(f"AVISO: modelo guardado con sklearn {paquete['sklearn']}, ahora tienes {sklearn.__version__}")
    return paquete["modelo"] if solo_modelo else paquete