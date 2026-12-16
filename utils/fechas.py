"""Utilidades de fechas: parseo flexible, formatos en español, rangos, días laborables, fecha juliana."""

import calendar
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

FechaLike = str | date | datetime

TZ_MADRID = ZoneInfo("Europe/Madrid")

MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

FORMATOS = [
    "%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d", "%d.%m.%Y",
    "%d/%m/%y", "%Y%m%d",
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
]


# ---------------------------------------------------------------------------
# Parseo y conversión
# ---------------------------------------------------------------------------

def parsear_fecha(texto: str, formatos: list[str] | None = None) -> datetime:
    """
    Prueba ISO y luego una lista de formatos habituales (prioriza día/mes sobre mes/día).
    Lanza ValueError si no encaja ninguno.
    """
    texto = texto.strip()
    try:
        return datetime.fromisoformat(texto)
    except ValueError:
        pass
    for fmt in formatos or FORMATOS:
        try:
            return datetime.strptime(texto, fmt)
        except ValueError:
            continue
    raise ValueError(f"Formato de fecha no reconocido: {texto!r}")


def a_date(valor: FechaLike) -> date:
    """Convierte str / datetime / date en date."""
    if isinstance(valor, datetime):
        return valor.date()
    if isinstance(valor, date):
        return valor
    return parsear_fecha(valor).date()


def ahora_madrid() -> datetime:
    """datetime actual con zona horaria de Madrid."""
    return datetime.now(TZ_MADRID)


def hoy_str(formato: str = "%Y-%m-%d") -> str:
    return date.today().strftime(formato)


# ---------------------------------------------------------------------------
# Formato en español (sin depender del locale del sistema)
# ---------------------------------------------------------------------------

def nombre_mes(fecha: FechaLike) -> str:
    return MESES[a_date(fecha).month - 1]


def nombre_dia(fecha: FechaLike) -> str:
    return DIAS[a_date(fecha).weekday()]


def formato_largo(fecha: FechaLike) -> str:
    """-> 'miércoles, 16 de diciembre de 2026'"""
    d = a_date(fecha)
    return f"{nombre_dia(d)}, {d.day} de {nombre_mes(d)} de {d.year}"


# ---------------------------------------------------------------------------
# Cálculos
# ---------------------------------------------------------------------------

def sumar_meses(fecha: FechaLike, meses: int) -> date:
    """Suma (o resta) meses ajustando el día: 31/01 + 1 mes -> 28/02."""
    d = a_date(fecha)
    total = d.month - 1 + meses
    anio, mes = d.year + total // 12, total % 12 + 1
    dia = min(d.day, calendar.monthrange(anio, mes)[1])
    return date(anio, mes, dia)


def inicio_mes(fecha: FechaLike) -> date:
    return a_date(fecha).replace(day=1)


def fin_mes(fecha: FechaLike) -> date:
    d = a_date(fecha)
    return d.replace(day=calendar.monthrange(d.year, d.month)[1])


def rango_fechas(inicio: FechaLike, fin: FechaLike, paso_dias: int = 1) -> list[date]:
    """Lista de fechas de inicio a fin, ambas incluidas."""
    ini, f = a_date(inicio), a_date(fin)
    return [ini + timedelta(days=i) for i in range(0, (f - ini).days + 1, paso_dias)]


def es_fin_de_semana(fecha: FechaLike) -> bool:
    return a_date(fecha).weekday() >= 5


def dias_laborables(inicio: FechaLike, fin: FechaLike, festivos: list[FechaLike] | None = None) -> int:
    """Cuenta los días de lunes a viernes entre dos fechas (ambas incluidas), restando los festivos."""
    no_laborables = {a_date(f) for f in festivos or []}
    return sum(
        1 for d in rango_fechas(inicio, fin)
        if not es_fin_de_semana(d) and d not in no_laborables
    )


def edad(nacimiento: FechaLike, referencia: FechaLike | None = None) -> int:
    n = a_date(nacimiento)
    r = a_date(referencia) if referencia else date.today()
    return r.year - n.year - ((r.month, r.day) < (n.month, n.day))


def semana_iso(fecha: FechaLike) -> int:
    return a_date(fecha).isocalendar().week


# ---------------------------------------------------------------------------
# Fecha juliana (formato típico de mainframe: AAAADDD / AADDD)
# ---------------------------------------------------------------------------

def a_juliana(fecha: FechaLike, corta: bool = False) -> str:
    """16/12/2026 -> '2026350'  (corta=True -> '26350')"""
    d = a_date(fecha)
    dia = d.timetuple().tm_yday
    return f"{d.year % 100:02d}{dia:03d}" if corta else f"{d.year}{dia:03d}"


def desde_juliana(juliana: str, pivote: int = 50) -> date:
    """'2026350' o '26350' -> date(2026, 12, 16). En la corta, AA < pivote = 20AA, si no 19AA."""
    juliana = juliana.strip()
    if len(juliana) == 5:
        aa = int(juliana[:2])
        anio = 2000 + aa if aa < pivote else 1900 + aa
        dia = int(juliana[2:])
    elif len(juliana) == 7:
        anio, dia = int(juliana[:4]), int(juliana[4:])
    else:
        raise ValueError(f"Fecha juliana no válida: {juliana!r}")
    return date(anio, 1, 1) + timedelta(days=dia - 1)