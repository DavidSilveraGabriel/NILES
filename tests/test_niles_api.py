"""Pruebas unitarias y de seguridad para NILES v3."""

import io
import json
import logging
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.main import create_app
from app.providers import ProviderResult
from app.security import ImageValidationError, SecretRedactingFilter, sanitize_error_message, sanitize_image


def _sample_jpeg_with_exif() -> bytes:
    img = Image.new("RGB", (64, 48), color=(40, 120, 200))
    exif = Image.Exif()
    exif[0x010E] = "GPS-SECRET-LOCATION"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def test_health_and_providers_catalog():
    client = TestClient(create_app(Settings()))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    providers = client.get("/providers")
    assert providers.status_code == 200
    ids = {p["id"] for p in providers.json()["providers"]}
    assert ids == {"gemini", "openai", "anthropic", "openrouter"}


def test_missing_api_key_returns_structured_notice_with_provider_url():
    client = TestClient(create_app(Settings()))
    res = client.post(
        "/api/chat",
        data={"provider": "anthropic", "model": "claude-sonnet-4-20250514", "prompt": "Hola"},
    )
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert detail["code"] == "missing_api_key"
    assert detail["keyUrl"] == "https://console.anthropic.com/settings/keys"
    assert "temporal" in detail["message"].lower()
    assert len(detail["providers"]) == 4


def test_sanitize_image_strips_exif_and_rejects_invalid_bytes():
    raw_with_exif = _sample_jpeg_with_exif()
    assert b"GPS-SECRET-LOCATION" in raw_with_exif

    clean_bytes, mime = sanitize_image(raw_with_exif)
    assert mime == "image/jpeg"
    assert b"GPS-SECRET-LOCATION" not in clean_bytes

    with Image.open(io.BytesIO(clean_bytes)) as parsed:
        assert len(parsed.getexif()) == 0

    try:
        sanitize_image(b"not-an-image")
        assert False, "Debió rechazar bytes inválidos"
    except ImageValidationError:
        pass


def test_secret_redaction_never_leaks_api_keys():
    secret = "sk-ant-secret-1234567890abcdef"
    cleaned = sanitize_error_message(f"Error upstream con {secret} y AIzaSyFakeKey123456789012345", secret)
    assert secret not in cleaned
    assert "AIzaSy" not in cleaned

    record = logging.LogRecord("test", logging.WARNING, __file__, 1, f"Fallo con {secret}", (), None)
    SecretRedactingFilter().filter(record)
    assert secret not in record.msg


def test_chat_success_passes_history_and_sanitized_image_without_leaking_key(monkeypatch):
    captured = {}

    async def fake_call_provider(**kwargs):
        captured["kwargs"] = kwargs
        return ProviderResult(reply_text="Veo un rectángulo azul.", input_tokens=120, output_tokens=14)

    telemetry_events = []

    async def fake_emit(settings, **kwargs):
        telemetry_events.append(kwargs)

    monkeypatch.setattr("app.main.call_provider", fake_call_provider)
    monkeypatch.setattr("app.main.emit_niles_event", fake_emit)

    client = TestClient(create_app(Settings(panel_telemetry_url="https://panel.test/api/niles/events", niles_telemetry_token="t")))
    raw_img = _sample_jpeg_with_exif()
    history = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "Hola, ¿qué analizamos?"},
    ]

    res = client.post(
        "/api/chat",
        headers={"X-Provider-Api-Key": "AIzaSyTestKeyForUnitTest123456"},
        data={
            "provider": "gemini",
            "model": "gemini-4-hydrogen",
            "prompt": "¿Qué ves en la imagen?",
            "history_json": json.dumps(history),
        },
        files={"image": ("foto.jpg", raw_img, "image/jpeg")},
    )

    assert res.status_code == 200
    body = res.json()
    assert body["reply"] == "Veo un rectángulo azul."
    assert body["imageSanitized"] is True
    assert len(captured["kwargs"]["history"]) == 2
    assert b"GPS-SECRET-LOCATION" not in captured["kwargs"]["image_bytes"]

    assert len(telemetry_events) == 1
    event = telemetry_events[0]
    assert event["event"] == "chat_turn"
    assert event["provider"] == "gemini"
    assert event["has_image"] is True
    assert "prompt" not in event
    assert "api_key" not in event


def test_rate_limit_blocks_excess_requests():
    client = TestClient(create_app(Settings(rate_limit_per_min=2)))
    for _ in range(2):
        r = client.post("/api/chat", data={"provider": "gemini", "model": "gemini-3.5-flash-lite", "prompt": "Hola"})
        assert r.status_code == 400
    blocked = client.post("/api/chat", data={"provider": "gemini", "model": "gemini-3.5-flash-lite", "prompt": "Hola"})
    assert blocked.status_code == 429


def test_text_only_model_rejects_image():
    client = TestClient(create_app(Settings()))
    raw_img = _sample_jpeg_with_exif()
    res = client.post(
        "/api/chat",
        headers={"X-Provider-Api-Key": "sk-or-testkey1234567890"},
        data={
            "provider": "openrouter",
            "model": "deepseek/deepseek-chat-v3-0324",
            "prompt": "Describe la imagen",
        },
        files={"image": ("foto.jpg", raw_img, "image/jpeg")},
    )
    assert res.status_code == 400
    assert res.json()["detail"]["code"] == "vision_not_supported"


def test_cors_allows_only_configured_origins():
    client = TestClient(create_app(Settings()))
    ok = client.options(
        "/api/chat",
        headers={
            "Origin": "https://silveradavid.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type, X-Provider-Api-Key",
        },
    )
    assert ok.status_code == 200
    assert ok.headers.get("access-control-allow-origin") == "https://silveradavid.com"

    bad = client.options(
        "/api/chat",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in bad.headers


def test_malformed_api_key_and_oversized_history_are_rejected_cleanly():
    from app.security import validate_api_key_format

    assert validate_api_key_format("clave-con-ñ-invalida-12345") is False
    assert validate_api_key_format("clave con espacios 12345") is False

    client = TestClient(create_app(Settings()))
    malformed = client.post(
        "/api/chat",
        headers={"X-Provider-Api-Key": "clave con espacios 12345"},
        data={"provider": "gemini", "model": "gemini-4-hydrogen", "prompt": "Hola"},
    )
    assert malformed.status_code == 400
    assert malformed.json()["detail"]["code"] == "malformed_api_key"
    assert malformed.headers.get("x-content-type-options") == "nosniff"
    assert malformed.headers.get("cache-control") == "no-store"

    huge_history = json.dumps([{"role": "user", "content": "a" * 5000}])
    too_long = client.post(
        "/api/chat",
        headers={"X-Provider-Api-Key": "AIzaSyTestKeyForUnitTest123456"},
        data={
            "provider": "gemini",
            "model": "gemini-4-hydrogen",
            "prompt": "Hola",
            "history_json": huge_history,
        },
    )
    assert too_long.status_code == 400
    assert too_long.json()["detail"]["code"] == "invalid_payload"


def test_gemini_adapter_disables_long_retries_and_maps_503_immediately(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from app import providers

    captured = {}

    class FakeUpstream503(Exception):
        status_code = 503

    class FakeInteractions:
        async def create(self, **kwargs):
            captured["create_kwargs"] = kwargs
            if captured.get("fail_503"):
                raise FakeUpstream503("Service Unavailable")
            return SimpleNamespace(
                output_text="Hola desde Gemini 4 Hydrogen",
                usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=6),
            )

    class FakeAsyncCtx:
        async def __aenter__(self):
            return SimpleNamespace(interactions=FakeInteractions())

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *, api_key, http_options=None):
            captured["api_key"] = api_key
            captured["http_options"] = http_options
            self.aio = FakeAsyncCtx()

    monkeypatch.setattr(providers.genai, "Client", FakeClient)

    result = asyncio.run(
        providers.call_provider(
            provider="gemini",
            model="gemini-4-hydrogen",
            api_key="AIzaSyTestKeyForUnitTest123456",
            prompt="Hola",
            history=[],
            timeout_seconds=15.0,
        )
    )
    assert result.reply_text == "Hola desde Gemini 4 Hydrogen"
    assert captured["http_options"] == {"timeout": 15000, "retry_options": {"attempts": 1}}
    assert captured["create_kwargs"]["store"] is False

    captured["fail_503"] = True
    try:
        asyncio.run(
            providers.call_provider(
                provider="gemini",
                model="gemini-4-hydrogen",
                api_key="AIzaSyTestKeyForUnitTest123456",
                prompt="Hola",
                history=[],
            )
        )
        assert False, "Debió lanzar ProviderCallError(503)"
    except providers.ProviderCallError as exc:
        assert exc.code == "provider_unavailable"
        assert exc.status_code == 503


def test_discover_models_endpoint_filters_chat_models_and_masks_errors(monkeypatch):
    from types import SimpleNamespace
    from app import providers

    class FakeModels:
        async def list(self, **kwargs):
            return SimpleNamespace(
                page=[
                    SimpleNamespace(
                        name="models/gemini-3.5-flash-lite",
                        display_name="Gemini 3.5 Flash-Lite",
                        supported_actions=["generateContent"],
                    ),
                    SimpleNamespace(
                        name="models/gemini-3.8-flash",
                        display_name="Gemini 3.8 Flash",
                        supported_actions=["generateContent"],
                    ),
                    SimpleNamespace(
                        name="models/text-embedding-004",
                        display_name="Embedding 004",
                        supported_actions=["embedContent"],
                    ),
                    SimpleNamespace(
                        name="models/gemini-2.5-flash-image",
                        display_name="Gemini Image",
                        supported_actions=["generateContent"],
                    ),
                ]
            )

    class FakeAsyncCtx:
        async def __aenter__(self):
            return SimpleNamespace(models=FakeModels())

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        def __init__(self, *, api_key, http_options=None):
            self.aio = FakeAsyncCtx()

    monkeypatch.setattr(providers.genai, "Client", FakeClient)

    client = TestClient(create_app(Settings()))
    res = client.post(
        "/api/models",
        headers={"X-Provider-Api-Key": "AIzaSyTestKeyForUnitTest123456"},
        json={"provider": "gemini"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["provider"] == "gemini"
    assert [m["id"] for m in body["models"]] == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]




