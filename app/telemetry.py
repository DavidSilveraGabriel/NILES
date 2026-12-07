"""Cliente de telemetría anónima hacia panel.silveradavid.com (sin prompts, imágenes ni claves)."""

import logging
from typing import Literal, Optional

import httpx

from app.config import Settings

logger = logging.getLogger("niles.telemetry")


async def emit_niles_event(
    settings: Settings,
    *,
    event: Literal["chat_turn", "chat_error"],
    provider: str,
    model: str,
    has_image: bool,
    latency_ms: int,
    error_code: Optional[str] = None,
) -> None:
    """Envía contadores agregados al Panel Personal; nunca bloquea ni falla el chat."""
    if not settings.panel_telemetry_url or not settings.niles_telemetry_token:
        return

    payload: dict[str, object] = {
        "version": 1,
        "event": event,
        "provider": provider,
        "model": model[:80],
        "hasImage": has_image,
        "latencyMs": max(0, min(int(latency_ms), 300_000)),
    }
    if error_code:
        payload["errorCode"] = error_code[:40]

    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            await client.post(
                settings.panel_telemetry_url,
                json=payload,
                headers={
                    "Authorization": f"Bearer {settings.niles_telemetry_token}",
                    "Content-Type": "application/json",
                },
            )
    except Exception as exc:
        logger.warning("No se pudo enviar telemetría de NILES (%s)", type(exc).__name__)
