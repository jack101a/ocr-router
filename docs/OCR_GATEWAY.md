# OCR Gateway API

Use this gateway from any app to extract text from images. It can use cloud
models and offline local OCR, with automatic fallback.

## Base URL

- Local server: `http://127.0.0.1:8787`
- Production: your public tunnel/domain URL

## Authentication

All OCR requests need a client key in the header:

```http
X-API-Key: <your-client-key>
```

Issue or manage client keys in the Admin UI → **API Keys → Issue Client Key**.

## Health check & Capabilities

```bash
curl http://127.0.0.1:8787/health
curl -H "X-API-Key: $OCR_CLIENT_KEY" http://127.0.0.1:8787/capabilities
```

`GET /capabilities` returns available engines, providers, languages, preprocess modes, merge modes, `post_rules`, saved presets, and server defaults so any client can configure itself dynamically.

## OCR endpoint

```http
POST /ocr
```

Accepts JSON or multipart form data.

### JSON request

```bash
curl -X POST http://127.0.0.1:8787/ocr \
  -H "X-API-Key: $OCR_CLIENT_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "image_base64": "<base64-image>",
    "mime_type": "image/png",
    "engine": "auto",
    "language": "auto"
  }'
```

`image_base64` may be raw base64 or a data URL such as
`data:image/png;base64,...`.

### Multipart request

```bash
curl -X POST http://127.0.0.1:8787/ocr \
  -H "X-API-Key: $OCR_CLIENT_KEY" \
  -F "file=@receipt.png;type=image/png" \
  -F "engine=auto" \
  -F "language=auto"
```

## Request fields

| Field | Type | Default | Notes |
|---|---|---|---|
| `image_base64` / `file` | string / file | required | JSON uses `image_base64`; multipart uses `file` |
| `mime_type` | string | auto-detected | JSON only, e.g. `image/png` |
| `engine` | string | `auto` | `auto`, `local`, `local_en`, or an enabled cloud provider/model family |
| `model` | string | auto | Force a model, e.g. `ppocr_v5_devanagari`, `ppocr_v5_en`, `gemini-3.5-flash-lite`, `nvidia/nemotron-ocr-v2`, `mistral-ocr-latest` |
| `language` | string | `auto` | `auto`, `hi`, `en`, or `devanagari` |
| `privacy` | string | `default` | `local_only` prevents cloud calls |
| `xerox_clean` | boolean | `false` | Legacy alias for `preprocess=xerox` |
| `preprocess` | string | `auto` | `auto`, `none`, `soft` (CLAHE/deskew), or `xerox` (aggressive B&W clean) |
| `strict_verbatim` | boolean | `false` | Enforces exact verbatim transcription with zero rephrasing |
| `include_boxes` | boolean | `false` | Returns normalized `[0..1000]` `boxes` (`[ymin, xmin, ymax, xmax]`) for Live Text overlays |
| `detect_entities` | boolean | `false` | Detects Indian KYC/action entities (`Aadhaar`, `PAN`, `IFSC`, `GSTIN`, `UPI`, `Phone`, `Email`, `PIN`, `Amt`, `Date`, `RC`, `DL`, `URL`) |
| `preset` | string | none | Optional server-saved preset slug; explicit request fields always override preset values |
| `allow_fallback` | boolean | `true` | Set `false` to fail instead of falling back when forcing a specific engine/model |
| `auto_rotate` | boolean | `true` | Auto-straighten sideways/EXIF-rotated captures before OCR |
| `detect_codes` | boolean | `false` | Decode QR codes (and barcodes when supported) and return `codes[]` |
| `ignore_regions` | array/JSON | `[]` | Normalized `[ymin, xmin, ymax, xmax]` boxes (`0..1000` or `0..1`) masked white before OCR |
| `merge_mode` | string | `raw` | Reconstruct text as `raw`, `paragraph`, `code`, or `singleline` |
| `use_cache` | boolean | `false` | Runs fresh every time by default; set `true` to allow 5-min RAM cache hits |
| `prompt` | string | server default | Custom instruction for cloud models |
| `post_rules` | object/string | `{}` | Optional text cleanup rules |

`post_rules` supports:

```json
{
  "strip_special": false,
  "strip_punctuation": false,
  "digits_only": false,
  "uppercase": false,
  "lowercase": false,
  "titlecase": false,
  "singleline": false,
  "abbreviate_address": false,
  "max_chars": 500
}
```

## Local engines

The gateway always has two offline fallback engines:

| Engine | Model ID | Languages |
|---|---|---|
| `local` | `ppocr_v5_devanagari` | Hindi/Devanagari + English |
| `local_en` | `ppocr_v5_en` | English |

Force local OCR:

```bash
curl -X POST http://127.0.0.1:8787/ocr \
  -H "X-API-Key: $OCR_CLIENT_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "image_base64": "<base64-image>",
    "engine": "local"
  }'
```

Prefer local-only processing and no cloud calls:

```json
{
  "image_base64": "<base64-image>",
  "privacy": "local_only"
}
```

Local engines are also used automatically when cloud models fail or are
unconfigured.

## Cloud models

Model IDs are managed in the Admin UI. Examples:

- `gemini-3.5-flash-lite`
- `nvidia/nemotron-ocr-v2`
- `nvidia/nemotron-3.5-super-vl-120b-a12b`
- `mistral-ocr-latest`
- OpenRouter models such as `google/gemma-4-31b-it:free`

To force a model:

```json
{
  "image_base64": "<base64-image>",
  "model": "nvidia/nemotron-ocr-v2"
}
```

To prefer a provider without pinning one model:

```json
{
  "image_base64": "<base64-image>",
  "engine": "nvidia"
}
```

## Response

```json
{
  "ok": true,
  "engine_used": "local",
  "model_used": "ppocr_v5_devanagari",
  "key_label": "env-legacy",
  "cached": false,
  "char_count": 123,
  "text": "extracted text",
  "latency_ms": 148,
  "routing": {
    "mode": "local_only",
    "reason": "privacy=local_only"
  }
}
```

- `engine_used` / `model_used` tell you what actually ran.
- `cached=true` means the same request hit the short-lived RAM cache.
- `routing` explains the chosen route.

## Errors

Common statuses:

- `400` invalid image, unsupported content type, or bad parameters
- `401` missing/invalid `X-API-Key`
- `413` image exceeds the 10 MB upload limit
- `429` rate limit exceeded
- `503` public OCR paused or no usable engine

## JavaScript example

```js
const res = await fetch("http://127.0.0.1:8787/ocr", {
  method: "POST",
  headers: {
    "X-API-Key": OCR_CLIENT_KEY,
    "Content-Type": "application/json"
  },
  body: JSON.stringify({
    image_base64: b64,
    mime_type: "image/png",
    engine: "auto",
    language: "auto"
  })
});

if (!res.ok) throw new Error(`OCR failed: ${res.status}`);
const data = await res.json();
console.log(data.text, data.engine_used, data.model_used);
```

## Python example

```python
import base64, requests

BASE_URL = "http://127.0.0.1:8787"
API_KEY = "your-client-key"

with open("receipt.png", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

res = requests.post(
    f"{BASE_URL}/ocr",
    headers={"X-API-Key": API_KEY},
    json={
        "image_base64": image_b64,
        "mime_type": "image/png",
        "engine": "auto",
        "language": "auto",
    },
    timeout=60,
)
res.raise_for_status()
print(res.json()["text"])
```

## Integration checklist

1. Get a client key from the Admin UI.
2. Send `X-API-Key` on every OCR request.
3. Start with `engine=auto`.
4. Use `privacy=local_only` or `engine=local` for sensitive images.
5. Read `engine_used` and `model_used` from the response for debugging.
6. Treat `429` as retry-later.
