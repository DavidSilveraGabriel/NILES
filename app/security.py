"""Utilidades de seguridad: sanitización de imágenes, redacción de secretos y rate limit."""

from collections import deque
import io
import logging
import re
import time
from typing import Deque, Dict, Tuple

from fastapi import Request
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_FORMATS: Dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

MAX_PIXELS = 4096 * 4096
MAX_DIMENSION = 4096
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z\-_]{20,}|sk-(?:ant-|or-|proj-)?[0-9A-Za-z\-_]{16,}|Bearer\s+[0-9A-Za-z\-_.]{12,})"
)


class ImageValidationError(ValueError):
    """Error controlado cuando la imagen incumple formato, tamaño o integridad."""


class SecretRedactingFilter(logging.Filter):
    """Enmascara tokens o API keys si aparecen accidentalmente en un log."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub("[REDACTED]", record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    _SECRET_PATTERN.sub("[REDACTED]", a) if isinstance(a, str) else a
                    for a in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: (_SECRET_PATTERN.sub("[REDACTED]", v) if isinstance(v, str) else v)
                    for k, v in record.args.items()
                }
        return True


def validate_api_key_format(api_key: str) -> bool:
    """Valida longitud y ASCII imprimible para evitar errores de encoding en headers HTTP."""
    return (
        12 <= len(api_key) <= 300
        and api_key.isascii()
        and not any(c.isspace() or ord(c) < 32 for c in api_key)
    )


def sanitize_error_message(message: str, api_key: str = "") -> str:
    """Elimina cualquier rastro de la API key y limita el tamaño del detalle de error."""
    cleaned = message or "Error inesperado del proveedor."
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = _SECRET_PATTERN.sub("[REDACTED]", cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned[:240]


def extract_client_ip(request: Request) -> str:
    """Obtiene la IP del cliente detrás de Cloudflare/Traefik sin confiar en listas vacías."""
    cf_ip = request.headers.get("cf-connecting-ip", "").strip()
    if cf_ip:
        return cf_ip[:64]
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        return xff.split(",")[0].strip()[:64]
    if request.client and request.client.host:
        return request.client.host[:64]
    return "unknown"


class SlidingWindowLimiter:
    """Limitador por IP en memoria con cota de entradas para evitar crecimiento ilimitado."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60, max_keys: int = 5000) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._buckets: Dict[str, Deque[float]] = {}

    def check(self, key: str, now: float | None = None) -> Tuple[bool, int]:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds

        if key not in self._buckets and len(self._buckets) >= self.max_keys:
            self._prune(cutoff)
            if len(self._buckets) >= self.max_keys:
                oldest_key = next(iter(self._buckets))
                self._buckets.pop(oldest_key, None)

        bucket = self._buckets.setdefault(key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(bucket[0] + self.window_seconds - ts) + 1)
            return False, retry_after

        bucket.append(ts)
        return True, 0

    def _prune(self, cutoff: float) -> None:
        stale = [k for k, q in self._buckets.items() if not q or q[-1] <= cutoff]
        for k in stale:
            self._buckets.pop(k, None)


def sanitize_image(raw_bytes: bytes, max_bytes: int = 5 * 1024 * 1024) -> Tuple[bytes, str]:
    """Valida tamaño, formato y dimensiones, y re-codifica la imagen sin metadatos EXIF/XMP."""
    if not raw_bytes:
        raise ImageValidationError("La imagen está vacía.")
    if len(raw_bytes) > max_bytes:
        mb = round(max_bytes / (1024 * 1024), 1)
        raise ImageValidationError(f"La imagen supera el máximo permitido de {mb} MB.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("El archivo no es una imagen válida (JPEG, PNG o WEBP).") from exc

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_FORMATS:
                raise ImageValidationError("Formato no soportado. Usá JPG, PNG o WEBP.")

            width, height = img.size
            if width <= 0 or height <= 0 or width > MAX_DIMENSION or height > MAX_DIMENSION:
                raise ImageValidationError("Las dimensiones de la imagen superan 4096×4096 px.")
            if width * height > MAX_PIXELS:
                raise ImageValidationError("La resolución total de la imagen supera el máximo permitido.")

            normalized = ImageOps.exif_transpose(img)
            if fmt == "JPEG" and normalized.mode not in ("RGB", "L"):
                normalized = normalized.convert("RGB")
            elif fmt in ("PNG", "WEBP") and normalized.mode not in ("RGB", "RGBA", "L"):
                normalized = normalized.convert("RGBA" if "A" in normalized.getbands() else "RGB")

            # Copia C-level de píxeles a un lienzo limpio para descartar EXIF, XMP y chunks auxiliares.
            clean = Image.new(normalized.mode, normalized.size)
            clean.paste(normalized)
            clean.info.clear()

            out = io.BytesIO()
            save_kwargs = {"quality": 90} if fmt in ("JPEG", "WEBP") else {"optimize": True}
            clean.save(out, format=fmt, **save_kwargs)
            return out.getvalue(), ALLOWED_IMAGE_FORMATS[fmt]
    except ImageValidationError:
        raise
    except (OSError, ValueError) as exc:
        raise ImageValidationError("No se pudo procesar la imagen de forma segura.") from exc
