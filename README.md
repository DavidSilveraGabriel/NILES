# NILES — API Multimodal Stateless (BYOK)

Backend en **Python 3.12 + FastAPI** para el asistente multimodal de [silveradavid.com/niles](https://silveradavid.com/niles).

## Arquitectura y seguridad

- **BYOK sin persistencia:** la API key del visitante viaja en el header `X-Provider-Api-Key`, se usa únicamente en memoria para esa petición y nunca se guarda en disco, base de datos ni logs.
- **Múltiples proveedores:** Google Gemini (`google-genai` Interactions API), OpenAI, Anthropic y OpenRouter.
- **Sanitización de imágenes:** validación de formato (`JPEG`, `PNG`, `WEBP`), tamaño máximo (`5 MB`), dimensiones máximas (`4096×4096`) y re-codificación con Pillow para eliminar metadatos EXIF/XMP.
- **Control de tráfico y CORS:** rate limit por IP en memoria y CORS explícito restringido a los orígenes configurados en `ALLOWED_ORIGINS`.
- **Telemetría anónima:** envío opcional server-to-server (`PANEL_TELEMETRY_URL` + `NILES_TELEMETRY_TOKEN`) solo con métricas agregadas (`provider`, `model`, `hasImage`, `latencyMs`, `errorCode`), sin prompts, imágenes ni API keys.

## Desarrollo local

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest
uvicorn app.main:app --reload --port 8000
```

## Variables de entorno (producción)

| Variable | Uso |
| --- | --- |
| `ALLOWED_ORIGINS` | Lista separada por comas de orígenes CORS permitidos (por defecto `https://silveradavid.com,https://www.silveradavid.com`) |
| `PANEL_TELEMETRY_URL` | URL de ingesta de telemetría en `panel.silveradavid.com` |
| `NILES_TELEMETRY_TOKEN` | Token Bearer compartido server-to-server con el panel |
| `RATE_LIMIT_PER_MIN` | Límite de consultas por IP por minuto (default `20`) |
