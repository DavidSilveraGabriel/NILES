"""Aplicación FastAPI para NILES v3 (stateless, BYOK y validación estricta)."""

import asyncio
import json
import logging
import time
from typing import Any, List, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from app.config import PROVIDERS, Settings
from app.providers import HistoryTurn, ProviderCallError, call_provider, list_available_models
from app.security import (
    ImageValidationError,
    SecretRedactingFilter,
    SlidingWindowLimiter,
    extract_client_ip,
    sanitize_error_message,
    sanitize_image,
    validate_api_key_format,
)
from app.telemetry import emit_niles_event

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(SecretRedactingFilter())

logger = logging.getLogger("niles.api")


class HistoryTurnIn(BaseModel):
    """Turno previo validado y acotado en longitud."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequestMeta(BaseModel):
    """Esquema estricto para validar proveedor, modelo, prompt e historial."""

    provider: str = Field(min_length=2, max_length=32)
    model: str = Field(min_length=2, max_length=120)
    prompt: str = Field(min_length=1, max_length=4000)
    history: List[HistoryTurnIn] = Field(default_factory=list, max_length=12)


class ModelsDiscoveryRequest(BaseModel):
    """Esquema para consultar modelos activos de un proveedor con BYOK."""

    provider: str = Field(min_length=2, max_length=32)


def _missing_key_detail(provider: str) -> dict[str, Any]:
    spec = PROVIDERS.get(provider)
    provider_label = spec.label if spec else "el proveedor elegido"
    key_url = spec.key_url if spec else None
    return {
        "code": "missing_api_key",
        "message": (
            f"Necesitás ingresar tu propia API key de {provider_label} para probar NILES en vivo. "
            "No usamos una clave del servidor ni guardamos la tuya: vive solo en la memoria de tu pestaña "
            "mientras probás. Creá una clave temporal de prueba y recordá revocarla o borrarla al terminar "
            "(esa gestión es tu responsabilidad)."
        ),
        "provider": provider,
        "keyUrl": key_url,
        "providers": [
            {"id": p.id, "label": p.label, "keyUrl": p.key_url}
            for p in PROVIDERS.values()
        ],
    }


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    limiter = SlidingWindowLimiter(max_requests=cfg.rate_limit_per_min, window_seconds=60)
    inflight_semaphore = asyncio.Semaphore(20)

    app = FastAPI(
        title="NILES Multimodal API",
        version="3.0.0",
        docs_url=None,
        redoc_url=None,
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Provider-Api-Key"],
        max_age=600,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "niles-api", "version": "3.0.0"}

    @app.get("/providers")
    async def list_providers() -> dict[str, Any]:
        return {
            "byokNotice": (
                "NILES funciona con tu propia API key (BYOK). La clave no se almacena en el navegador ni en el servidor: "
                "solo se usa en memoria durante tu consulta. Usá una clave temporal de prueba y recordá borrarla luego."
            ),
            "providers": [
                {
                    "id": spec.id,
                    "label": spec.label,
                    "keyUrl": spec.key_url,
                    "models": [
                        {"id": m.id, "label": m.label, "supportsVision": m.supports_vision}
                        for m in spec.models
                    ],
                }
                for spec in PROVIDERS.values()
            ],
        }

    @app.post("/api/models")
    async def discover_models(
        request: Request,
        payload: ModelsDiscoveryRequest,
        x_provider_api_key: Optional[str] = Header(None, alias="X-Provider-Api-Key"),
    ) -> dict[str, Any]:
        client_ip = extract_client_ip(request)
        allowed, retry_after = limiter.check(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail={"code": "rate_limited", "message": "Demasiadas consultas en poco tiempo. Esperá unos segundos."},
                headers={"Retry-After": str(retry_after)},
            )

        provider_id = payload.provider.strip().lower()
        api_key = (x_provider_api_key or "").strip()
        if not api_key:
            raise HTTPException(status_code=400, detail=_missing_key_detail(provider_id))
        if not validate_api_key_format(api_key):
            raise HTTPException(
                status_code=400,
                detail={"code": "malformed_api_key", "message": "El formato de la API key no es válido."},
            )

        if inflight_semaphore.locked():
            raise HTTPException(
                status_code=503,
                detail={"code": "server_busy", "message": "Servidor ocupado en este momento. Intentá en unos segundos."},
            )

        async with inflight_semaphore:
            try:
                models = await list_available_models(
                    provider=provider_id,
                    api_key=api_key,
                    timeout_seconds=min(12.0, cfg.provider_timeout_seconds),
                )
            except ProviderCallError as exc:
                safe_msg = sanitize_error_message(exc.message, api_key)
                raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": safe_msg}) from exc
            except Exception as exc:
                safe_err = sanitize_error_message(str(exc), api_key)
                logger.exception("Error inesperado listando modelos en proveedor=%s: %s", provider_id, safe_err)
                raise HTTPException(
                    status_code=500,
                    detail={"code": "internal_error", "message": "No se pudieron consultar los modelos disponibles."},
                ) from exc

        return {
            "provider": provider_id,
            "source": "live",
            "models": [
                {"id": m.id, "label": m.label, "supportsVision": m.supports_vision}
                for m in models
            ],
        }

    @app.post("/api/chat")
    async def chat(
        request: Request,
        background_tasks: BackgroundTasks,
        provider: str = Form(..., max_length=32),
        model: str = Form(..., max_length=100),
        prompt: str = Form(..., max_length=4500),
        history_json: str = Form("[]", max_length=60_000),
        image: Optional[UploadFile] = File(None),
        x_provider_api_key: Optional[str] = Header(None, alias="X-Provider-Api-Key"),
    ) -> JSONResponse:
        client_ip = extract_client_ip(request)
        allowed, retry_after = limiter.check(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail={"code": "rate_limited", "message": "Demasiadas consultas en poco tiempo. Esperá unos segundos."},
                headers={"Retry-After": str(retry_after)},
            )

        provider_id = provider.strip().lower()
        api_key = (x_provider_api_key or "").strip()
        if not api_key:
            raise HTTPException(status_code=400, detail=_missing_key_detail(provider_id))
        if not validate_api_key_format(api_key):
            raise HTTPException(
                status_code=400,
                detail={"code": "malformed_api_key", "message": "El formato de la API key no es válido."},
            )

        try:
            raw_history = json.loads(history_json or "[]")
            if not isinstance(raw_history, list):
                raise ValueError("history must be a list")
            meta = ChatRequestMeta(
                provider=provider_id,
                model=model.strip(),
                prompt=prompt.strip(),
                history=[
                    HistoryTurnIn(role=item["role"], content=item["content"].strip())
                    for item in raw_history[-cfg.max_history_turns :]
                    if isinstance(item, dict) and item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str) and item.get("content").strip()
                ],
            )
        except (ValueError, KeyError, ValidationError):
            raise HTTPException(
                status_code=400,
                detail={"code": "invalid_payload", "message": "Revisá el mensaje o el historial enviado."},
            )

        if len(meta.prompt) > cfg.max_prompt_chars:
            raise HTTPException(
                status_code=400,
                detail={"code": "prompt_too_long", "message": f"El mensaje supera el máximo de {cfg.max_prompt_chars} caracteres."},
            )

        image_bytes: Optional[bytes] = None
        image_mime: Optional[str] = None
        if image is not None and image.filename:
            raw_image = await image.read(cfg.max_image_bytes + 1)
            try:
                image_bytes, image_mime = sanitize_image(raw_image, max_bytes=cfg.max_image_bytes)
            except ImageValidationError as exc:
                raise HTTPException(
                    status_code=400,
                    detail={"code": "invalid_image", "message": str(exc)},
                )

        if inflight_semaphore.locked():
            raise HTTPException(
                status_code=503,
                detail={"code": "server_busy", "message": "El servicio está atendiendo varias consultas simultáneas. Intentá en unos segundos."},
            )

        started = time.perf_counter()
        try:
            async with inflight_semaphore:
                result = await call_provider(
                    provider=meta.provider,
                    model=meta.model,
                    api_key=api_key,
                    prompt=meta.prompt,
                    history=[HistoryTurn(role=h.role, content=h.content) for h in meta.history],
                    image_bytes=image_bytes,
                    image_mime=image_mime,
                    timeout_seconds=cfg.provider_timeout_seconds,
                )
        except ProviderCallError as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            logger.warning("Fallo controlado en proveedor=%s modelo=%s code=%s", meta.provider, meta.model, exc.code)
            background_tasks.add_task(
                emit_niles_event,
                cfg,
                event="chat_error",
                provider=meta.provider,
                model=meta.model,
                has_image=image_bytes is not None,
                latency_ms=latency_ms,
                error_code=exc.code,
            )
            raise HTTPException(
                status_code=exc.status_code,
                detail={"code": exc.code, "message": sanitize_error_message(exc.message, api_key)},
            )

        latency_ms = int((time.perf_counter() - started) * 1000)
        background_tasks.add_task(
            emit_niles_event,
            cfg,
            event="chat_turn",
            provider=meta.provider,
            model=meta.model,
            has_image=image_bytes is not None,
            latency_ms=latency_ms,
        )

        return JSONResponse(
            content={
                "reply": result.reply_text,
                "provider": meta.provider,
                "model": meta.model,
                "imageSanitized": image_bytes is not None,
                "latencyMs": latency_ms,
                "usage": {
                    "inputTokens": result.input_tokens,
                    "outputTokens": result.output_tokens,
                },
            },
            headers={"Cache-Control": "no-store"},
        )

    return app


app = create_app()
