from io import BytesIO
from types import SimpleNamespace

import av
import numpy as np
import pytest

from app.config import SAMPLE_RATE
from app.errors import APIError
from app.services import audio
from tests.helpers import encoded_audio, wav_bytes


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(lambda: wav_bytes(4800), id="wav"),
        pytest.param(lambda: encoded_audio("mp3", "libmp3lame"), id="mp3"),
        pytest.param(lambda: encoded_audio("ipod", "aac"), id="m4a"),
    ],
)
def test_supported_formats_normalize_to_mono_float32(payload):
    decoded = audio.decode_audio(BytesIO(payload()), 1)
    assert decoded.samples.dtype == np.float32
    assert decoded.samples.ndim == 1
    assert np.any(decoded.samples)
    assert 0.29 < decoded.duration_seconds < 0.40


def test_resamples_stereo_and_accepts_exact_duration_limit():
    decoded = audio.decode_audio(BytesIO(wav_bytes(8000, rate=8000, channels=2)), 1)
    assert len(decoded.samples) == SAMPLE_RATE
    assert decoded.duration_seconds == 1
    with pytest.raises(APIError) as rejected:
        audio.decode_audio(BytesIO(wav_bytes(SAMPLE_RATE + 1)), 1)
    assert rejected.value.detail.code == "audio_too_long"


def test_duration_rejection_stops_before_next_decoder_frame(monkeypatch):
    source = BytesIO()
    closed = []

    class Decoder:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            closed.append(True)

        def demux(self, _stream):
            frame = av.AudioFrame(format="s16", layout="mono", samples=SAMPLE_RATE + 1)
            frame.sample_rate = SAMPLE_RATE
            yield SimpleNamespace(is_corrupt=False, decode=lambda: [frame])
            pytest.fail("Demuxer was advanced beyond the first oversized frame")

    monkeypatch.setattr(audio.av, "open", lambda *_args, **_kwargs: Decoder())
    monkeypatch.setattr(audio, "_audio_stream", lambda _container: object())
    with pytest.raises(APIError) as rejected:
        audio.decode_audio(source, 1)
    assert rejected.value.detail.code == "audio_too_long"
    assert closed == [True]


def test_decoder_disallows_secondary_input(monkeypatch):
    def request_secondary_input(_source, *, mode, io_open):
        assert mode == "r"
        io_open("unused-reference", 0, {})

    monkeypatch.setattr(audio.av, "open", request_secondary_input)
    with pytest.raises(APIError) as rejected:
        audio.decode_audio(BytesIO(), 1)
    assert rejected.value.status_code == 415
    assert "unused-reference" not in str(rejected.value)
