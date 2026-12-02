# Audio Transcription Pipeline

A local FastAPI service that turns uploaded WAV, MP3, or M4A recordings into text with segment timestamps. It uses the pretrained multilingual Whisper base model through Faster Whisper. The service runs on one CPU process, using PyAV for media decoding and CTranslate2 for inference.

## How it works

One slot covers upload, decode, inference, and cleanup. The HTTP handler bounds the multipart stream and checks the size of its single `file` field. PyAV probes the uploaded bytes and decodes them to 16 kHz mono. The decoder counts normalized samples and stops as soon as the duration limit is crossed. A worker thread consumes all Faster Whisper segments, then the API returns the complete JSON response and releases the slot. A disconnected client can leave a running worker to finish safely.

| Path | Responsibility |
|---|---|
| `app/main.py` | App startup, model lifecycle, health, and OpenAPI |
| `app/api/transcription.py` | Multipart parsing, admission, and request cleanup |
| `app/services/audio.py` | Format detection, decoding, resampling, and duration limit |
| `app/services/transcription.py` | Local model loading, inference, timing, and segment assembly |
| `app/config.py`, `app/schemas.py`, `app/errors.py` | Validated limits, response schemas, and API errors |
| `tests/` | Deterministic tests and separate offline real-model acceptance runner |
| `docs/system-design.md` | Production design proposal |
| `requirements.lock.txt` | Pinned Python dependencies |

## Local setup

Use Linux or WSL and Python 3.11. The verified environment used Python 3.11.18 and uv 0.13.10. For a new checkout with uv available on `PATH`, create the virtual environment from the pinned snapshot. Existing working virtual environments can be reused. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

~~~bash
uv python install 3.11.18
uv venv --python 3.11.18
uv pip sync --python .venv/bin/python requirements.lock.txt
~~~

The model cache is ignored by Git. Reuse an existing cache by setting `ATP_MODEL_CACHE` to its absolute path. For a new cache, fetch the pinned revision once while online. Use the same revision and directory layout for offline startup. [Systran model card](https://huggingface.co/Systran/faster-whisper-base)

~~~bash
HF_HUB_OFFLINE=0 .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

from app.config import MODEL_ID, MODEL_REVISION

snapshot_download(
    repo_id=MODEL_ID,
    revision=MODEL_REVISION,
    cache_dir=".local-models",
    allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
)
PY
~~~

From the repository root, start the server with one Uvicorn worker.

~~~bash
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
~~~

Startup loads the pinned snapshot once and reports an error if a required file is missing or the model cannot load. The model requests CPU INT8 with four CPU threads and one model worker. The reference CPU selected `int8_float32`. Transcription uses beam size five and VAD. Audio decoding uses PyAV's bundled libraries. The runtime requires neither a system FFmpeg executable nor a transcription API key.

## API

~~~bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS -F 'file=@/path/to/recording.wav' http://127.0.0.1:8000/v1/transcriptions
~~~

Swagger is available at `http://127.0.0.1:8000/docs`. Expand `POST /v1/transcriptions`, select a file, and execute the request. The default Swagger page loads its browser assets from a CDN. The HTTP API, the OpenAPI JSON at `/openapi.json`, and cached inference work offline.

The response includes the model ID, detected language and language probability when available, decoded duration, server processing time, complete text, and ordered segments. Each segment has `start_seconds`, `end_seconds`, and `text`. Processing time covers decoding through segment consumption. HTTP upload and response serialization are outside that timer. Language probability describes language identification. The following is an actual silent-audio response with time rounded to milliseconds.

~~~json
{
  "model": "Systran/faster-whisper-base",
  "language": null,
  "language_probability": null,
  "duration_seconds": 3.0,
  "processing_seconds": 0.024,
  "text": "",
  "segments": []
}
~~~

### Input and limits

The service supports decodable WAV, MP3, and audio-only M4A with AAC or ALAC. It checks the parsed container and audio stream, independent of the filename or declared MIME type. Digital silence returns an empty transcript immediately after decode. For other audio, VAD can produce an empty transcript when it detects no speech.

| Setting | Default | How it is enforced |
|---|---:|---|
| `ATP_MAX_AUDIO_BYTES` | 25 MiB, or 26,214,400 bytes | The parsed file is checked before decoding |
| `ATP_MAX_REQUEST_BYTES` | 26 MiB, or 27,262,976 bytes | Actual multipart bytes are counted even without `Content-Length` |
| `ATP_MAX_DURATION_SECONDS` | 300 seconds | Normalized 16 kHz samples are counted during decode |
| `ATP_MODEL_CACHE` | `.local-models/` under the project root | Required files must exist in the pinned snapshot |
| Active uploads and transcriptions | 1 per process | Admission is immediate. A busy process returns `503` and `Retry-After: 1` |

All three numeric environment limits are positive integers. The multipart limit must exceed the file limit to leave room for its envelope. A high-bitrate file can reach the byte limit first. A slow upload occupies the sole slot. This is a loopback service for local assessment use.

| HTTP | Meaning |
|---|---|
| `200` | Successful transcription or valid audio with no detected speech |
| `413` | Size or decoded duration limit exceeded |
| `415` | Detected unsupported format or unsupported audio stream configuration |
| `422` | Missing, empty, incomplete, unrecognized, or malformed upload |
| `503` | Unavailable or busy service |
| `500` | Unexpected processing failure with a generic response |

The error response is `{"error":{"code":"invalid_audio","message":"The uploaded audio could not be decoded."}}` with the code and message specific to the failure. PyAV probe or corruption errors map to `422`. The service logs only the exception type for unexpected HTTP processing errors. Upload spools and decoding resources are closed after processing. The API returns transcript data and discards the upload and temporary working data after processing.

## Verification

~~~bash
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m pytest -q
~~~

The pytest suite uses generated media and mocked inference. GitHub Actions installs the pinned snapshot and runs the same deterministic checks. The real-model runner is separate. It expects `sample.wav`, `sample.mp3`, and `sample.m4a` under `artifacts/audio/` and a prepared local cache. It creates longer and silent fixtures under `artifacts/audio/generated/` and writes sanitized metrics to `artifacts/results/m3-acceptance.json`.

~~~bash
HF_HUB_OFFLINE=1 .venv/bin/python -B -m tests.real_model_acceptance
~~~

## Measured local performance

The reference machine was a WSL2 Ubuntu 26.04 LTS guest with an Intel i7-6600U, two physical cores, four logical threads, and 7.7 GiB RAM. RTF is processing time divided by audio duration. M1 measured inference in a local format smoke test. M3 measured processing through the HTTP service, including decode. The three short files encode the same recording.

| Run | Format | Audio length | Measured time | RTF | Segments |
|---|---|---:|---:|---:|---:|
| M1 | WAV | 20.096 s | 5.771 s | 0.287 | 3 |
| M1 | MP3 | 20.096 s | 5.221 s | 0.260 | 3 |
| M1 | M4A | 20.096 s | 5.752 s | 0.286 | 3 |
| M3 | WAV | 20.096 s | 12.201 s | 0.607 | 3 |
| M3 | MP3 | 20.096 s | 7.332 s | 0.365 | 3 |
| M3 | M4A | 20.096 s | 9.386 s | 0.467 | 3 |
| M3 | Longer WAV | 60.288 s | 24.989 s | 0.414 | 10 |

All listed timestamps passed validation. In M1, WAV and M4A matched exactly. MP3 omitted `a` and one adjacent space in segment 3. Timestamp pairs matched across all three. These are single-recording measurements. Wording and latency can vary with the input and machine load.

For the longer M3 request, the Uvicorn process had a sampled peak resident set size of **451.6 MiB**. The warm baseline was 317.1 MiB. The runner sampled Linux `/proc/<pid>/status` `VmRSS` roughly every 50 ms. A simultaneous request received `503` with `Retry-After: 1` while health returned `200`. Exact 300-second silent audio succeeded. An input one normalized sample longer received `413`. Malformed and truncated WAV inputs received `422`, followed by a successful silent request.

## Limitations and production design

The application is synchronous from the client's perspective and retains decoded audio in memory up to the configured limit. One slow request can delay admission for other users. Whisper can miss or change words, and VAD behavior depends on the recording. A corrupt file that the decoder can interpret as a valid stream may still be accepted. The decode checks and limits are designed for this local application.

For multi-user deployment, direct uploads, tenant-scoped storage, durable jobs, bounded retries, and asynchronous status endpoints are covered in the [system design proposal](docs/system-design.md).

## AI assistance

The project owner authorized local AI-assisted development. Codex helped implement the backend, write and run tests, review defects, document measurements, and draft the owner-only assessment and walkthrough materials. Employer policy remained unconfirmed during preparation. The owner reviews the code and disclosures and is responsible for the recording and submission.
