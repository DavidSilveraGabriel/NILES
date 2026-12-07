"""Configuración y catálogo de proveedores para NILES."""

from dataclasses import dataclass, field
import os
from typing import Dict, List


@dataclass(frozen=True)
class ModelOption:
    """Descriptor público de un modelo admitido."""

    id: str
    label: str
    supports_vision: bool


@dataclass(frozen=True)
class ProviderSpec:
    """Descriptor público de un proveedor y su URL oficial de claves."""

    id: str
    label: str
    key_url: str
    models: List[ModelOption]


PROVIDERS: Dict[str, ProviderSpec] = {
    "gemini": ProviderSpec(
        id="gemini",
        label="Google Gemini",
        key_url="https://aistudio.google.com/apikey",
        models=[
            ModelOption(id="gemini-4-hydrogen", label="Gemini 4 Hydrogen", supports_vision=True),
            ModelOption(id="gemini-4-argon", label="Gemini 4 Argon", supports_vision=True),
            ModelOption(id="gemini-3.5-flash-lite", label="Gemini 3.5 Flash-Lite", supports_vision=True),
        ],
    ),
    "openai": ProviderSpec(
        id="openai",
        label="OpenAI",
        key_url="https://platform.openai.com/api-keys",
        models=[
            ModelOption(id="gpt-4o-mini", label="GPT-4o mini", supports_vision=True),
            ModelOption(id="gpt-4o", label="GPT-4o", supports_vision=True),
        ],
    ),
    "anthropic": ProviderSpec(
        id="anthropic",
        label="Anthropic",
        key_url="https://console.anthropic.com/settings/keys",
        models=[
            ModelOption(id="claude-sonnet-4-20250514", label="Claude Sonnet 4", supports_vision=True),
            ModelOption(id="claude-3-5-haiku-latest", label="Claude 3.5 Haiku", supports_vision=True),
        ],
    ),
    "openrouter": ProviderSpec(
        id="openrouter",
        label="OpenRouter",
        key_url="https://openrouter.ai/keys",
        models=[
            ModelOption(id="openai/gpt-4o-mini", label="OpenAI GPT-4o mini (via OpenRouter)", supports_vision=True),
            ModelOption(id="anthropic/claude-sonnet-4", label="Claude Sonnet 4 (via OpenRouter)", supports_vision=True),
            ModelOption(id="google/gemini-2.5-flash", label="Gemini 2.5 Flash (via OpenRouter)", supports_vision=True),
            ModelOption(id="deepseek/deepseek-chat-v3-0324", label="DeepSeek V3 (solo texto)", supports_vision=False),
        ],
    ),
}

DEFAULT_ORIGINS = [
    "https://silveradavid.com",
    "https://www.silveradavid.com",
]


def _parse_origins(raw: str) -> List[str]:
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    return [o for o in origins if o != "*"]


@dataclass(frozen=True)
class Settings:
    """Configuración del servidor cargada desde variables de entorno."""

    allowed_origins: List[str] = field(default_factory=lambda: list(DEFAULT_ORIGINS))
    panel_telemetry_url: str = ""
    niles_telemetry_token: str = ""
    rate_limit_per_min: int = 20
    max_image_bytes: int = 5 * 1024 * 1024
    max_prompt_chars: int = 4000
    max_history_turns: int = 12
    provider_timeout_seconds: float = 45.0

    @classmethod
    def from_env(cls) -> "Settings":
        raw_origins = os.getenv("ALLOWED_ORIGINS", "")
        origins = _parse_origins(raw_origins) or list(DEFAULT_ORIGINS)
        return cls(
            allowed_origins=origins,
            panel_telemetry_url=os.getenv("PANEL_TELEMETRY_URL", "").strip(),
            niles_telemetry_token=os.getenv("NILES_TELEMETRY_TOKEN", "").strip(),
            rate_limit_per_min=max(1, int(os.getenv("RATE_LIMIT_PER_MIN", "20"))),
            max_image_bytes=max(65_536, int(os.getenv("MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))),
            max_prompt_chars=max(200, int(os.getenv("MAX_PROMPT_CHARS", "4000"))),
            max_history_turns=max(2, int(os.getenv("MAX_HISTORY_TURNS", "12"))),
            provider_timeout_seconds=max(5.0, float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "45.0"))),
        )
