# NILES v3 — API Multimodal Stateless (BYOK)

<p align="center">
  <img src="src/imgs/cover.png" alt="Portada de NILES" width="760">
</p>

**NILES** es un asistente multimodal stateless en **Python 3.12 + FastAPI** diseñado bajo arquitectura **BYOK (*Bring Your Own Key*)** y conectado a la interfaz nativa de [silveradavid.com/niles](https://silveradavid.com/niles/).

Permite conversar con historial en memoria y analizar imágenes (`JPEG`, `PNG`, `WEBP`) conectando con **Google Gemini**, **OpenAI**, **Anthropic** u **OpenRouter** sin almacenar claves de API, prompts ni archivos adjuntos en servidor.

---

## Arquitectura actual

```
silveradavid.com/niles/ (Astro + Vanilla JS, clave en RAM)
        │
        ├── POST /api/chat (HTTPS + Header X-Provider-Api-Key)
        │        │
        ▼        ▼
niles-api.silveradavid.com (FastAPI + Docker en Coolify)
  ├── app/security.py   ──▶ Validación ASCII de clave, rate limit IP, redacción de logs,
  │                         sanitización Pillow (sin EXIF/XMP, máx. 5 MB / 4096×4096 px)
  ├── app/providers.py  ──▶ Adaptadores stateless (google-genai Interactions API store=False,
  │                         AsyncOpenAI / OpenRouter, AsyncAnthropic)
  └── app/telemetry.py  ──▶ Eventos agregados M2M (Bearer token) hacia panel.silveradavid.com
                            [solo conteos y latencia; cero prompts, imágenes o API keys]
```

### Estructura del repositorio

```text
NILES/
├── app/
│   ├── __init__.py
│   ├── config.py        # Catálogo público de proveedores/modelos y configuración por entorno
│   ├── main.py          # Endpoints FastAPI, CORS explícito, cabeceras de seguridad y límites
│   ├── providers.py     # Adaptadores unificados para Gemini, OpenAI, Anthropic y OpenRouter
│   ├── security.py      # Rate limit IP, sanitización Pillow, redacción de secretos y validación
│   └── telemetry.py     # Envío asíncrono no bloqueante de métricas agregadas al Panel
├── tests/
│   └── test_niles_api.py # Suite pytest (validación, EXIF, CORS, redacción, rate limit)
├── src/imgs/            # Recursos gráficos del repositorio
├── Dockerfile           # Imagen Python 3.12-slim con usuario no-root `niles` y HEALTHCHECK
├── requirements.txt     # Dependencias de producción y pruebas
├── AGENTS.md            # Reglas e invariantes de seguridad del repositorio
└── README.md
```

---

## Proveedores y endpoints

| Endpoint | Método | Función |
| --- | --- | --- |
| `/health` | `GET` | Healthcheck del contenedor (`status`, `service`, `version`). |
| `/providers` | `GET` | Catálogo inicial de proveedores, modelos recomendados, soporte de visión y URLs oficiales. |
| `/api/models` | `POST` | Lista de forma stateless los modelos actualmente disponibles para la API key ingresada (`X-Provider-Api-Key`). |
| `/api/chat` | `POST` | Procesa `multipart/form-data` (`provider`, `model`, `prompt`, `history_json`, `image` opcional) usando `X-Provider-Api-Key`. |

### Proveedores soportados
- **Google Gemini:** `google-genai` (>= 3.5.0) sobre Interactions API con `store=False` (por defecto `gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-argon` + detección en vivo por cuenta).
- **OpenAI:** `openai` (`gpt-4o-mini`, `gpt-4o`).
- **Anthropic:** `anthropic` (`claude-sonnet-4-20250514`, `claude-3-5-haiku-latest`).
- **OpenRouter:** cliente compatible con OpenAI (`openai/gpt-4o-mini`, `anthropic/claude-sonnet-4`, `google/gemini-2.5-flash`, `deepseek/deepseek-chat-v3-0324` solo texto).

---

## Medidas de seguridad implementadas

1. **Cero persistencia de API keys (BYOK):**
   - La clave viaja únicamente por HTTPS en el header `X-Provider-Api-Key`, se valida como ASCII imprimible sin espacios (`12–300` caracteres) y se descarta al finalizar el request.
   - Nunca se escribe en disco, base de datos, sesiones ni cookies. En el navegador (`silveradavid.com/niles/`), vive solo en una variable de memoria RAM y se limpia al cerrar la pestaña (`pagehide`) o con **Borrar clave**.
2. **Redacción en logs y errores:**
   - `SecretRedactingFilter` en el logger y `sanitize_error_message()` enmascaran patrones (`AIza...`, `sk-...`, `sk-ant-...`, `sk-or-...`, `Bearer ...`) y cualquier coincidencia exacta con la clave recibida antes de responder al cliente.
3. **Sanitización de imágenes y protección contra decompression bombs:**
   - Límite de entrada (`5 MB`), verificación de formato real (`JPEG`, `PNG`, `WEBP` vía Pillow), límite de dimensiones (`4096×4096 px` y `Image.MAX_IMAGE_PIXELS = 16 MP`), corrección de orientación (`ImageOps.exif_transpose`) y copia de píxeles a un lienzo nuevo con `info.clear()` para eliminar **EXIF, GPS, XMP y chunks auxiliares**.
4. **Límites de entrada, concurrencia y tráfico:**
   - Validación estricta con Pydantic (`prompt <= 4000` chars, `history <= 12` turnos de `<= 4000` chars, `history_json <= 60 000` chars).
   - Rate limiter por IP (`SlidingWindowLimiter`, 20 req/min por defecto con cota máxima de claves en memoria) y semáforo global de concurrencia (`20` peticiones simultáneas como tope).
5. **Perímetro HTTP y contenedor:**
   - CORS restringido a orígenes explícitos (`ALLOWED_ORIGINS`, nunca `*`), cabeceras `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer` y `Cache-Control: no-store`.
   - Contenedor Docker corriendo como usuario sin privilegios (`niles`) y documentación Swagger/ReDoc deshabilitada en producción.
6. **Telemetría anónima M2M:**
   - Envía únicamente `{ version, event, provider, model, hasImage, latencyMs, errorCode }` a `PANEL_TELEMETRY_URL` con `Authorization: Bearer <NILES_TELEMETRY_TOKEN>`. Jamás incluye prompts, respuestas, imágenes, IP ni API keys.

### Guardas de infraestructura y perímetro (Cloudflare y Coolify)
- **Cloudflare `SSL/TLS Full (Strict)` + Rate Limiting en el edge:** reforzar `POST /api/chat` con regla WAF/Rate Limit en Cloudflare, dado que el limitador en Python (`SlidingWindowLimiter`) reside en memoria por proceso y se reinicia en cada despliegue.
- **Bloqueo de bypass directo al origen (`CF-Connecting-IP`):** proteger el servidor de origen con **Authenticated Origin Pulls** (mTLS) en Cloudflare o restringiendo los puertos `80`/`443` del VPS a rangos IP de Cloudflare para que no puedan falsearse `CF-Connecting-IP` ni `X-Forwarded-For`.
- **Cuotas de CPU y RAM en Coolify:** configurar límites de CPU/memoria en el contenedor `SilveraDavid_niles_api` para aislar picos de decodificación Pillow (hasta `20` peticiones simultáneas de imágenes de hasta `16 MP`) del resto de servicios en el VPS.

---

## Desarrollo local y pruebas

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest tests -v
uvicorn app.main:app --reload --port 8000
```

## Variables de entorno (producción)

| Variable | Descripción | Valor por defecto |
| --- | --- | --- |
| `ALLOWED_ORIGINS` | Orígenes CORS autorizados (separados por coma, nunca `*`) | `https://silveradavid.com,https://www.silveradavid.com` |
| `PANEL_TELEMETRY_URL` | Endpoint M2M de ingesta en `panel.silveradavid.com` | `""` (desactivado) |
| `NILES_TELEMETRY_TOKEN` | Token Bearer compartido server-to-server con el panel | `""` (desactivado) |
| `RATE_LIMIT_PER_MIN` | Máximo de consultas por IP por minuto | `20` |
| `MAX_IMAGE_BYTES` | Tamaño máximo de imagen en bytes | `5242880` (5 MB) |
| `MAX_PROMPT_CHARS` | Longitud máxima del prompt | `4000` |
| `MAX_HISTORY_TURNS` | Máximo de turnos de historial aceptados | `12` |
| `PROVIDER_TIMEOUT_SECONDS` | Timeout por llamada al proveedor de IA | `45.0` |

## Licencia

Distribuido bajo licencia MIT. Ver [LICENSE](LICENSE).
