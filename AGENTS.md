# NILES — reglas del repositorio

## Stack y propósito
- API stateless multimodal en Python 3.12 + FastAPI (`app/main.py`) con arquitectura BYOK (*Bring Your Own Key*).
- Proveedores soportados: Google Gemini (`google-genai` Interactions API), OpenAI, Anthropic y OpenRouter.
- Despliegue en Coolify mediante `Dockerfile` (puerto `8000`, endpoint `/health`).

## Reglas de seguridad (invariantes)
- **Cero persistencia de API keys**: las claves llegan por request en el header `X-Provider-Api-Key`, se usan solo en memoria para esa llamada y nunca se escriben en disco, base de datos, sesiones ni logs.
- **Cero persistencia de prompts ni imágenes**: las imágenes subidas se validan con Pillow (`JPEG`, `PNG`, `WEBP`, máx. 5 MiB y 4096 px por lado) y se re-codifican en memoria eliminando metadatos EXIF/IPTC/XMP antes de reenviarlas.
- **Telemetría anónima**: únicamente contadores/latencias agregados hacia `PANEL_TELEMETRY_URL` con `NILES_TELEMETRY_TOKEN` (sin prompts, sin imágenes, sin IP y sin API keys).
- **CORS explícito**: nunca usar `*`; solo los orígenes declarados en `ALLOWED_ORIGINS`.

## Verificación
- Ejecutar `pytest` desde la raíz del repositorio antes de commitear o desplegar.
