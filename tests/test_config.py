from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.config import MIB, MODEL_ID, MODEL_REVISION, Settings
from app.schemas import Segment, TranscriptionResponse
from app.services import transcription


def test_defaults_and_environment(monkeypatch, tmp_path):
    defaults = Settings()
    assert (defaults.max_audio_bytes, defaults.max_request_bytes) == (25 * MIB, 26 * MIB)
    assert defaults.max_duration_seconds == 300
    monkeypatch.setenv("ATP_MODEL_CACHE", str(tmp_path))
    monkeypatch.setenv("ATP_MAX_DURATION_SECONDS", "30")
    assert Settings.from_environment().model_cache == tmp_path
    assert Settings.from_environment().max_duration_seconds == 30


@pytest.mark.parametrize(
    "values",
    [
        {"max_audio_bytes": 0},
        {"max_duration_seconds": -1},
        {"max_duration_seconds": "unknown"},
        {"max_request_bytes": 25 * MIB},
    ],
)
def test_invalid_limits(values):
    with pytest.raises(ValidationError):
        Settings(**values)


@pytest.mark.parametrize(
    "changes",
    [
        {"language_probability": 1.01},
        {"processing_seconds": float("inf")},
        {"segments": [Segment(start_seconds=0, end_seconds=2, text="too long")]},
        {
            "segments": [
                Segment(start_seconds=0.5, end_seconds=0.6, text="a"),
                Segment(start_seconds=0.4, end_seconds=0.7, text="b"),
            ]
        },
    ],
)
def test_response_rejects_invalid_measurements(changes):
    response = {
        "model": MODEL_ID,
        "language": "en",
        "language_probability": 0.5,
        "duration_seconds": 1,
        "processing_seconds": 0.25,
        "text": "a",
        "segments": [],
    }
    with pytest.raises(ValidationError):
        TranscriptionResponse.model_validate(response | changes)


def test_load_model_uses_cache_and_requested_configuration(monkeypatch, tmp_path):
    base = tmp_path / "models--Systran--faster-whisper-base"
    snapshot = base / "snapshots" / MODEL_REVISION
    snapshot.mkdir(parents=True)
    for filename in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
        (snapshot / filename).write_text("fixture")

    def loader(path, **kwargs):
        return SimpleNamespace(path=path, kwargs=kwargs)

    settings = Settings(model_cache=tmp_path)
    monkeypatch.setattr(transcription, "WhisperModel", loader)
    model = transcription.load_model(settings)
    assert model.path == str(snapshot)
    assert model.kwargs == {
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 4,
        "num_workers": 1,
        "local_files_only": True,
    }
    (snapshot / "model.bin").unlink()
    with pytest.raises(RuntimeError, match="Could not load the cached"):
        transcription.load_model(settings)
