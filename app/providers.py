"""Adaptadores stateless por proveedor para NILES."""

import asyncio
import base64
from dataclasses import dataclass
import re
from typing import Any, Dict, List, Literal, Optional, Sequence

from anthropic import AsyncAnthropic
from google import genai
import httpx
from openai import AsyncOpenAI

from app.config import PROVIDERS, ModelOption

SYSTEM_PROMPT = (
    "Eres NILES, un asistente multimodal útil, claro y conciso. "
    "Responde en el mismo idioma del usuario y describe únicamente lo que realmente observas en la imagen o el texto."
)


class ProviderCallError(Exception):
    """Error controlado al invocar al proveedor seleccionado."""

    def __init__(self, code: str, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class HistoryTurn:
    """Turno previo de la conversación en memoria del cliente."""

    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class ProviderResult:
    """Respuesta unificada de cualquier proveedor."""

    reply_text: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{1,119}$")
_GEMINI_EXCLUDED_TOKENS = (
    "embedding",
    "imagen",
    "veo",
    "lyria",
    "tts",
    "transcribe",
    "robotics",
    "decision",
    "aqa",
    "bisect",
    "nano-banana",
    "-image",
)
_OPENAI_EXCLUDED_TOKENS = ("audio", "realtime", "transcribe", "tts", "search", "image", "instruct", "diarize")


def validate_model(provider: str, model: str, has_image: bool) -> None:
    """Verifica proveedor, formato seguro del modelo y compatibilidad de imagen."""
    spec = PROVIDERS.get(provider)
    if not spec:
        raise ProviderCallError("unsupported_provider", "Proveedor no soportado.", status_code=400)

    if not MODEL_ID_PATTERN.match(model):
        raise ProviderCallError("unsupported_model", f"El modelo '{model}' no tiene un identificador válido.", status_code=400)

    option = next((m for m in spec.models if m.id == model), None)
    if option and has_image and not option.supports_vision:
        raise ProviderCallError(
            "vision_not_supported",
            f"El modelo {option.label} es solo de texto y no admite imágenes.",
            status_code=400,
        )


def _merge_with_curated(provider: str, discovered: Sequence[ModelOption], limit: int = 25) -> List[ModelOption]:
    curated = PROVIDERS[provider].models
    by_id = {m.id: m for m in discovered}
    ordered: List[ModelOption] = []
    seen = set()
    for c in curated:
        if c.id in by_id:
            ordered.append(by_id[c.id])
            seen.add(c.id)
    for m in discovered:
        if m.id not in seen:
            ordered.append(m)
            seen.add(m.id)
        if len(ordered) >= limit:
            break
    return ordered or list(curated)


async def list_available_models(
    *,
    provider: str,
    api_key: str,
    timeout_seconds: float = 12.0,
) -> List[ModelOption]:
    """Consulta de forma stateless los modelos habilitados para esa API key."""
    spec = PROVIDERS.get(provider)
    if not spec:
        raise ProviderCallError("unsupported_provider", "Proveedor no soportado.", status_code=400)

    try:
        if provider == "gemini":
            http_options = {
                "timeout": max(1000, int(timeout_seconds * 1000)),
                "retry_options": {"attempts": 1},
            }
            async with genai.Client(api_key=api_key, http_options=http_options).aio as client:
                pager = await asyncio.wait_for(
                    client.models.list(config={"page_size": 100}),
                    timeout=timeout_seconds,
                )
                found: List[ModelOption] = []
                for item in getattr(pager, "page", []) or []:
                    raw_name = getattr(item, "name", "") or ""
                    mid = raw_name.removeprefix("models/")
                    if not (mid.startswith("gemini-") or mid.startswith("gemma-")):
                        continue
                    lowered = mid.lower()
                    if any(tok in lowered for tok in _GEMINI_EXCLUDED_TOKENS):
                        continue
                    actions = [a.lower() for a in (getattr(item, "supported_actions", None) or [])]
                    if actions and "generatecontent" not in actions:
                        continue
                    label = (getattr(item, "display_name", None) or mid).strip()
                    found.append(ModelOption(id=mid, label=label, supports_vision=not mid.startswith("gemma-")))
                return _merge_with_curated("gemini", found)

        if provider == "openai":
            client = AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)
            page = await asyncio.wait_for(client.models.list(), timeout=timeout_seconds)
            raw_ids = sorted(
                (getattr(m, "id", "") for m in getattr(page, "data", []) or []),
                reverse=True,
            )
            found = [
                ModelOption(id=mid, label=mid, supports_vision=True)
                for mid in raw_ids
                if mid.startswith(("gpt-4", "gpt-5", "o3", "o4"))
                and not any(tok in mid.lower() for tok in _OPENAI_EXCLUDED_TOKENS)
            ]
            return _merge_with_curated("openai", found)

        if provider == "anthropic":
            client = AsyncAnthropic(api_key=api_key, timeout=timeout_seconds, max_retries=0)
            page = await asyncio.wait_for(client.models.list(limit=30), timeout=timeout_seconds)
            found = [
                ModelOption(
                    id=m.id,
                    label=(getattr(m, "display_name", None) or m.id).strip(),
                    supports_vision=True,
                )
                for m in (getattr(page, "data", []) or [])
                if getattr(m, "id", "").startswith("claude-")
            ]
            return _merge_with_curated("anthropic", found)

        if provider == "openrouter":
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                key_resp = await client.get(
                    "https://openrouter.ai/api/v1/key",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                if key_resp.status_code in (401, 403):
                    raise ProviderCallError(
                        "invalid_api_key",
                        "La API key ingresada fue rechazada por el proveedor. Verificá que esté activa y sin espacios extra.",
                        status_code=401,
                    )
                models_resp = await client.get(
                    "https://openrouter.ai/api/v1/models",
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                if models_resp.status_code >= 400:
                    return list(spec.models)
                payload = models_resp.json()
                curated_ids = {m.id for m in spec.models}
                found = []
                for item in payload.get("data", []) or []:
                    mid = item.get("id", "")
                    if mid not in curated_ids and not mid.startswith(("openai/gpt-", "anthropic/claude-", "google/gemini-", "deepseek/")):
                        continue
                    modalities = (item.get("architecture") or {}).get("input_modalities") or []
                    supports_vision = "image" in modalities if modalities else (mid != "deepseek/deepseek-chat-v3-0324")
                    label = (item.get("name") or mid).strip()
                    found.append(ModelOption(id=mid, label=label, supports_vision=supports_vision))
                return _merge_with_curated("openrouter", found)
    except ProviderCallError:
        raise
    except Exception as exc:
        raise _classify_upstream_error(exc) from exc

    return list(spec.models)


def _classify_upstream_error(exc: Exception) -> ProviderCallError:
    status = getattr(exc, "status_code", None)
    text = str(exc)
    lowered = text.lower()
    if status in (401, 403) or "api key" in lowered or "invalid_api_key" in lowered or "unauthorized" in lowered or "authentication" in lowered:
        return ProviderCallError(
            "invalid_api_key",
            "La API key ingresada fue rechazada por el proveedor. Verificá que esté activa y sin espacios extra.",
            status_code=401,
        )
    if status == 404 or "not found" in lowered or "does not exist" in lowered:
        return ProviderCallError(
            "model_unavailable",
            "El modelo seleccionado no está disponible para tu API key o región en este momento.",
            status_code=400,
        )
    if status == 429 or "rate limit" in lowered or "quota" in lowered or "insufficient_quota" in lowered:
        return ProviderCallError(
            "provider_quota_exceeded",
            "El proveedor rechazó la consulta por límite de cuota o rate limit de tu API key.",
            status_code=429,
        )
    if status == 503 or "503" in lowered or "service unavailable" in lowered or "overloaded" in lowered or "high demand" in lowered:
        return ProviderCallError(
            "provider_unavailable",
            "El modelo devolvió 503 (saturación o indisponibilidad temporal en el proveedor). Probá de nuevo en unos segundos o cambiá de modelo (por ejemplo, Gemini 3.5 Flash-Lite).",
            status_code=503,
        )
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) or "timeout" in lowered:
        return ProviderCallError("provider_timeout", "El proveedor tardó demasiado en responder.", status_code=504)
    return ProviderCallError("provider_error", "El proveedor devolvió un error al procesar la consulta.", status_code=502)


async def call_provider(
    *,
    provider: str,
    model: str,
    api_key: str,
    prompt: str,
    history: Sequence[HistoryTurn],
    image_bytes: Optional[bytes] = None,
    image_mime: Optional[str] = None,
    timeout_seconds: float = 45.0,
) -> ProviderResult:
    """Ejecuta la consulta de forma stateless sin persistir la clave ni el contenido."""
    validate_model(provider, model, has_image=image_bytes is not None)

    try:
        if provider == "gemini":
            return await asyncio.wait_for(
                _call_gemini_async(
                    api_key=api_key,
                    model=model,
                    prompt=prompt,
                    history=history,
                    image_bytes=image_bytes,
                    image_mime=image_mime,
                    timeout_seconds=timeout_seconds,
                ),
                timeout=timeout_seconds,
            )
        if provider in ("openai", "openrouter"):
            return await _call_openai_compatible(
                provider=provider,
                api_key=api_key,
                model=model,
                prompt=prompt,
                history=history,
                image_bytes=image_bytes,
                image_mime=image_mime,
                timeout_seconds=timeout_seconds,
            )
        if provider == "anthropic":
            return await _call_anthropic(
                api_key=api_key,
                model=model,
                prompt=prompt,
                history=history,
                image_bytes=image_bytes,
                image_mime=image_mime,
                timeout_seconds=timeout_seconds,
            )
    except ProviderCallError:
        raise
    except Exception as exc:
        raise _classify_upstream_error(exc) from exc

    raise ProviderCallError("unsupported_provider", "Proveedor no soportado.", status_code=400)


async def _call_gemini_async(
    *,
    api_key: str,
    model: str,
    prompt: str,
    history: Sequence[HistoryTurn],
    image_bytes: Optional[bytes],
    image_mime: Optional[str],
    timeout_seconds: float,
) -> ProviderResult:
    steps: List[Dict[str, Any]] = []
    for turn in history:
        step_type = "user_input" if turn.role == "user" else "model_output"
        steps.append({"type": step_type, "content": [{"type": "text", "text": turn.content}]})

    current_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    if image_bytes and image_mime:
        current_content.append(
            {
                "type": "image",
                "data": base64.b64encode(image_bytes).decode("ascii"),
                "mime_type": image_mime,
            }
        )
    steps.append({"type": "user_input", "content": current_content})

    # Sin reintentos automáticos largos (p. ej. Retry-After: 30 en HTTP 503) para responder rápido al usuario.
    http_options = {
        "timeout": max(1000, int(timeout_seconds * 1000)),
        "retry_options": {"attempts": 1},
    }
    async with genai.Client(api_key=api_key, http_options=http_options).aio as client:
        interaction = await client.interactions.create(
            model=model,
            input=steps,
            system_instruction=SYSTEM_PROMPT,
            store=False,
        )
    reply_text = (getattr(interaction, "output_text", None) or "").strip()
    if not reply_text:
        raise ProviderCallError("empty_response", "El modelo devolvió una respuesta vacía.", status_code=502)

    usage = getattr(interaction, "usage", None)
    return ProviderResult(
        reply_text=reply_text,
        input_tokens=getattr(usage, "total_input_tokens", None) if usage else None,
        output_tokens=getattr(usage, "total_output_tokens", None) if usage else None,
    )


async def _call_openai_compatible(
    *,
    provider: str,
    api_key: str,
    model: str,
    prompt: str,
    history: Sequence[HistoryTurn],
    image_bytes: Optional[bytes],
    image_mime: Optional[str],
    timeout_seconds: float,
) -> ProviderResult:
    kwargs: Dict[str, Any] = {"api_key": api_key, "timeout": timeout_seconds, "max_retries": 0}
    if provider == "openrouter":
        kwargs["base_url"] = "https://openrouter.ai/api/v1"
        kwargs["default_headers"] = {
            "HTTP-Referer": "https://silveradavid.com/niles",
            "X-Title": "NILES by Silvera David",
        }

    client = AsyncOpenAI(**kwargs)
    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history:
        messages.append({"role": turn.role, "content": turn.content})

    if image_bytes and image_mime:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}},
                ],
            }
        )
    else:
        messages.append({"role": "user", "content": prompt})

    completion = await client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=1500,
    )
    reply_text = (completion.choices[0].message.content or "").strip() if completion.choices else ""
    if not reply_text:
        raise ProviderCallError("empty_response", "El modelo devolvió una respuesta vacía.", status_code=502)

    usage = getattr(completion, "usage", None)
    return ProviderResult(
        reply_text=reply_text,
        input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
        output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
    )


async def _call_anthropic(
    *,
    api_key: str,
    model: str,
    prompt: str,
    history: Sequence[HistoryTurn],
    image_bytes: Optional[bytes],
    image_mime: Optional[str],
    timeout_seconds: float,
) -> ProviderResult:
    client = AsyncAnthropic(api_key=api_key, timeout=timeout_seconds, max_retries=0)
    messages: List[Dict[str, Any]] = [{"role": turn.role, "content": turn.content} for turn in history]

    if image_bytes and image_mime:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": image_mime,
                            "data": b64,
                        },
                    },
                ],
            }
        )
    else:
        messages.append({"role": "user", "content": prompt})

    message = await client.messages.create(
        model=model,
        max_tokens=1500,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    parts = [getattr(block, "text", "") for block in getattr(message, "content", []) if getattr(block, "type", "") == "text"]
    reply_text = "\n".join(p for p in parts if p).strip()
    if not reply_text:
        raise ProviderCallError("empty_response", "El modelo devolvió una respuesta vacía.", status_code=502)

    usage = getattr(message, "usage", None)
    return ProviderResult(
        reply_text=reply_text,
        input_tokens=getattr(usage, "input_tokens", None) if usage else None,
        output_tokens=getattr(usage, "output_tokens", None) if usage else None,
    )
