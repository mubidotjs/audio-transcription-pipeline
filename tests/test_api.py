import asyncio
import threading
from contextlib import suppress

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette import formparsers

from app.config import MODEL_ID, Settings
from app.main import create_app
from tests.helpers import FakeWhisper, encoded_audio, wav_bytes

UPLOAD = "/v1/transcriptions"
CONTENT_TYPE = "multipart/form-data; boundary=boundary"
START = (
    b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="input.wav"\r\n'
    b"Content-Type: audio/wav\r\n\r\n"
)
END = b"\r\n--boundary--\r\n"


def send_audio(client, data=None, filename="input.wav"):
    payload = wav_bytes() if data is None else data
    return client.post(UPLOAD, files={"file": (filename, payload, "application/octet-stream")})


@pytest.fixture
def backend():
    model = FakeWhisper()
    loads = []

    def load(settings):
        loads.append(settings)
        return model

    with TestClient(create_app(Settings(), model_loader=load)) as client:
        yield client, model, loads


@pytest.fixture
def spools(monkeypatch):
    original = formparsers.SpooledTemporaryFile
    handles = []

    def track(*args, **kwargs):
        file = original(*args, **kwargs)
        handles.append(file)
        return file

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track)
    return handles


def test_api_model_reuse_segment_consumption_and_swagger(backend):
    client, model, loads = backend
    assert client.get("/health").json() == {"status": "ok", "model": MODEL_ID}
    assert "SwaggerUIBundle" in client.get("/docs").text
    schema = client.get("/openapi.json").json()
    field = schema["paths"][UPLOAD]["post"]["requestBody"]["content"]["multipart/form-data"]
    assert field["schema"]["required"] == ["file"]
    for name in ("input.wav", "misnamed.bin"):
        response = send_audio(client, filename=name)
        assert response.status_code == 200
        data = response.json()
        assert data["model"] == MODEL_ID
        assert data["duration_seconds"] == pytest.approx(0.1)
        assert data["processing_seconds"] > 0
        assert data["language"] == "en"
        assert data["language_probability"] == 0.95
        assert data["text"] == "First. Second."
        assert data["segments"] == [
            {"start_seconds": 0.01, "end_seconds": 0.04, "text": "First."},
            {"start_seconds": 0.04, "end_seconds": 0.1, "text": "Second."},
        ]
    assert len(loads) == 1
    assert model.completed == 2
    assert all(kwargs == {"beam_size": 5, "vad_filter": True} for _, kwargs in model.calls)


@pytest.mark.parametrize(
    "request_kind, expected_code",
    [
        ("no_multipart", "invalid_upload"),
        ("wrong_field", "invalid_upload"),
        ("empty_file", "invalid_upload"),
        ("duplicate", "invalid_upload"),
        ("corrupt_wav", "invalid_audio"),
        ("truncated_wav", "invalid_audio"),
    ],
)
def test_invalid_uploads(backend, request_kind, expected_code):
    client, model, _ = backend
    inputs = {
        "no_multipart": {},
        "wrong_field": {"files": {"wrong": ("input.wav", wav_bytes())}},
        "empty_file": {"files": {"file": ("empty.wav", b"")}},
        "duplicate": {
            "files": [("file", ("a.wav", wav_bytes())), ("file", ("b.wav", wav_bytes()))]
        },
        "corrupt_wav": {"files": {"file": ("bad.wav", b"RIFF\xff\xff\x00\x00WAVE")}},
        "truncated_wav": {"files": {"file": ("partial.wav", wav_bytes()[:-2])}},
    }
    response = client.post(UPLOAD, **inputs[request_kind])
    assert response.status_code == 422
    assert response.json()["error"]["code"] == expected_code
    assert not model.calls


def test_unsupported_audio_cannot_bypass_validation_by_label(backend):
    client, model, _ = backend
    unsupported = encoded_audio("flac", "flac")
    response = client.post(UPLOAD, files={"file": ("input.wav", unsupported, "audio/wav")})
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_audio"
    assert not model.calls


def test_silence_returns_no_speech_and_does_not_call_model(backend):
    client, model, _ = backend
    response = send_audio(client, wav_bytes(amplitude=0))
    assert response.status_code == 200
    data = response.json()
    assert data["segments"] == []
    assert data["text"] == ""
    assert data["language"] is None and data["language_probability"] is None
    assert data["duration_seconds"] == pytest.approx(0.1)
    assert not model.calls


def test_vad_empty_result_omits_language(monkeypatch, backend):
    client, model, _ = backend
    from types import SimpleNamespace

    monkeypatch.setattr(
        model,
        "transcribe",
        lambda *_args, **_kwargs: (
            iter(()),
            SimpleNamespace(language="en", language_probability=0.5),
        ),
    )
    response = send_audio(client)
    assert response.status_code == 200
    assert response.json()["language"] is None
    assert response.json()["segments"] == []


def test_file_limit_separate_from_request_limit():
    data = wav_bytes()
    model = FakeWhisper()
    settings = Settings(max_audio_bytes=len(data), max_request_bytes=len(data) + 1024)
    with TestClient(create_app(settings, model_loader=lambda _: model)) as client:
        assert send_audio(client, data).status_code == 200
        response = send_audio(client, data + b"x")
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "file_too_large"
    assert len(model.calls) == 1


def test_duration_violation_never_calls_inference():
    model = FakeWhisper()
    with TestClient(create_app(Settings(max_duration_seconds=1), lambda _: model)) as client:
        response = send_audio(client, wav_bytes(16001))
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "audio_too_long"
        assert not model.calls
        assert send_audio(client).status_code == 200


@pytest.mark.parametrize("content_length", [None, "1", "above-limit"])
def test_streaming_request_limit_enforced_even_without_trustworthy_header(content_length, spools):
    payload = wav_bytes(600_000)
    limit = len(payload) // 2
    settings = Settings(max_audio_bytes=limit - 1, max_request_bytes=limit)
    app = create_app(settings, lambda _: FakeWhisper())
    sent = []

    async def stream():
        for chunk in (START, payload[: limit // 2], payload[limit // 2 :], END):
            sent.append(len(chunk))
            yield chunk

    headers = {"Content-Type": CONTENT_TYPE}
    if content_length is not None:
        headers["Content-Length"] = (
            str(limit + 1) if content_length == "above-limit" else content_length
        )

    async def exercise():
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            response = await client.post(UPLOAD, content=stream(), headers=headers)
            assert response.status_code == 413
            assert response.json()["error"]["code"] == "request_too_large"
            if content_length == "above-limit":
                assert not sent and not spools
            else:
                assert len(sent) == 3
                assert spools and all(handle.closed for handle in spools)
            recovered = await client.post(UPLOAD, files={"file": ("ok.wav", wav_bytes())})
            assert recovered.status_code == 200

    asyncio.run(exercise())


def test_exact_multipart_boundary():
    payload = wav_bytes()
    message = START + payload + END
    settings = Settings(max_audio_bytes=len(payload), max_request_bytes=len(message))
    with TestClient(create_app(settings, lambda _: FakeWhisper())) as client:
        accepted = client.post(UPLOAD, content=message, headers={"Content-Type": CONTENT_TYPE})
        assert accepted.status_code == 200
        rejected = client.post(
            UPLOAD, content=message + b"x", headers={"Content-Type": CONTENT_TYPE}
        )
        assert rejected.status_code == 413


def test_truncated_multipart_closes_spooled_file_and_recovers(backend, spools):
    client, _, _ = backend
    response = client.post(
        UPLOAD,
        content=START + wav_bytes(600_000),
        headers={"Content-Type": CONTENT_TYPE},
    )
    assert response.status_code == 422
    assert spools and all(handle.closed for handle in spools)
    assert send_audio(client).status_code == 200


def test_decoder_and_lazy_inference_failures_close_files_and_recover(
    backend, spools, monkeypatch, caplog
):
    client, model, _ = backend
    response = send_audio(client, b"invalid" * 175_000)
    assert response.status_code == 422
    assert spools[-1].closed

    original = model.transcribe

    def fail(*args, **kwargs):
        segments, info = original(*args, **kwargs)

        def broken():
            yield next(segments)
            raise RuntimeError("private canary")

        return broken(), info

    monkeypatch.setattr(model, "transcribe", fail)
    response = send_audio(client)
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "private canary" not in response.text
    assert "private canary" not in caplog.text
    assert spools[-1].closed
    monkeypatch.setattr(model, "transcribe", original)
    assert send_audio(client).status_code == 200


def test_cancelled_handler_keeps_worker_slot_and_file_until_inference_finishes(spools):
    async def exercise():
        loop = asyncio.get_running_loop()
        entered, release = asyncio.Event(), threading.Event()

        class BlockingWhisper(FakeWhisper):
            def transcribe(self, samples, **kwargs):
                if not entered.is_set():
                    loop.call_soon_threadsafe(entered.set)
                    assert release.wait(timeout=5), "Test failed to release blocking inference"
                return super().transcribe(samples, **kwargs)

        app = create_app(Settings(), lambda _: BlockingWhisper())
        transport = httpx.ASGITransport(app=app)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        ):
            request = asyncio.create_task(
                client.post(UPLOAD, files={"file": ("x.wav", wav_bytes())})
            )
            try:
                await asyncio.wait_for(entered.wait(), timeout=3)
                assert (await asyncio.wait_for(client.get("/health"), timeout=1)).status_code == 200
                job = app.state.runtime.job
                assert job is not None
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
                overloaded = await client.post(UPLOAD, files={"file": ("x.wav", wav_bytes())})
                assert overloaded.status_code == 503
                assert overloaded.headers["Retry-After"] == "1"
                assert overloaded.json()["error"]["code"] == "capacity_exhausted"
                assert spools and not spools[0].closed
                assert not job.done()
                release.set()
                await asyncio.wait_for(asyncio.shield(job), timeout=3)
                assert spools[0].closed
                valid = await client.post(UPLOAD, files={"file": ("x.wav", wav_bytes())})
                assert valid.status_code == 200
            finally:
                release.set()
                if not request.done():
                    request.cancel()
                    with suppress(asyncio.CancelledError):
                        await request

    asyncio.run(exercise())


def test_disconnect_during_upload_closes_partial_file_and_releases_slot(spools):
    async def exercise():
        model = FakeWhisper()
        app = create_app(Settings(), lambda _: model)
        received = iter(
            [
                {"type": "http.request", "body": START + wav_bytes(600_000), "more_body": True},
                {"type": "http.disconnect"},
            ]
        )
        sent = []

        async def receive():
            return next(received)

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": UPLOAD,
            "headers": [(b"content-type", CONTENT_TYPE.encode())],
            "query_string": b"",
            "scheme": "http",
            "http_version": "1.1",
        }
        async with app.router.lifespan_context(app):
            await app(scope, receive, send)
            assert sent[0]["status"] == 422
            assert spools and all(file.closed for file in spools)
            assert not app.state.runtime.slot.locked()
            assert not model.calls

    asyncio.run(exercise())


def test_unavailable_model_has_health_and_upload_503():
    app = create_app(Settings(), lambda _: FakeWhisper())
    client = TestClient(app)  # The lifespan has not initialized a model.
    assert client.get("/health").json()["error"]["code"] == "model_unavailable"
    assert send_audio(client).status_code == 503


def test_cleanup_failure_has_stable_error_and_releases_slot(backend, monkeypatch):
    client, model, _ = backend
    from starlette.datastructures import FormData

    original = FormData.close

    async def fail_once(form):
        await original(form)
        monkeypatch.setattr(FormData, "close", original)
        raise OSError("private canary")

    monkeypatch.setattr(FormData, "close", fail_once)
    response = client.post(UPLOAD, files={"wrong": ("input.wav", wav_bytes())})
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "private canary" not in response.text
    assert not model.calls
    assert send_audio(client).status_code == 200
