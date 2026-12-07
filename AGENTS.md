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

## Reglas de infraestructura y perímetro (Cloudflare y Coolify)
- **Cloudflare `SSL/TLS Full (Strict)` y Rate Limiting en el edge**: mantener `niles-api.silveradavid.com` detrás del proxy de Cloudflare con `SSL/TLS Full (Strict)` y regla WAF/Rate Limit en el edge sobre `POST /api/chat` (`SlidingWindowLimiter` vive en RAM por proceso y se reinicia en cada despliegue).
- **Protección contra bypass directo al origen (`CF-Connecting-IP`)**: el backend lee `CF-Connecting-IP` y `X-Forwarded-For` para limitar por IP. Mantener el origen protegido mediante **Authenticated Origin Pulls** (mTLS) en Cloudflare o restringiendo los puertos `80`/`443` del VPS a los rangos IP oficiales de Cloudflare para evitar falsificación de cabeceras.
- **Límites de CPU y RAM del contenedor en Coolify**: mantener cuotas acotadas de CPU y memoria en `SilveraDavid_niles_api` para que la decodificación concurrente en Pillow (hasta `20` peticiones simultáneas de imágenes de hasta `16 MP` / `5 MiB`) no degrade otros servicios compartidos en el mismo VPS (`SilveraDavid_panel`, `EzraCore`).

## Verificación
- Ejecutar `pytest` desde la raíz del repositorio antes de commitear o desplegar.
