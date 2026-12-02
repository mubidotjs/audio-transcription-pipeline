from dataclasses import dataclass
from typing import BinaryIO

import av
import numpy as np
from av.stream import Disposition
from numpy.typing import NDArray

from app.config import SAMPLE_RATE
from app.errors import APIError


@dataclass(frozen=True)
class DecodedAudio:
    samples: NDArray[np.float32]

    @property
    def duration_seconds(self) -> float:
        return len(self.samples) / SAMPLE_RATE


def _audio_stream(container: av.container.InputContainer) -> av.AudioStream:
    formats = set(container.format.name.split(","))
    if formats.isdisjoint({"wav", "mp3", "m4a"}):
        raise APIError(415, "unsupported_audio", "Supported audio formats are WAV, MP3 and M4A.")
    if not container.streams.audio:
        raise APIError(422, "invalid_audio", "The recording has no audio stream.")

    stream = container.streams.audio[0]
    if "m4a" in formats:
        video = any(
            not (stream.disposition & Disposition.attached_pic)
            for stream in container.streams.video
        )
        if video or stream.codec_context.name not in {"aac", "alac"}:
            raise APIError(415, "unsupported_audio", "M4A must contain AAC or ALAC audio.")
    return stream


def _reject_secondary_input(_url: str, _flags: int, _options: dict[str, str]) -> None:
    raise APIError(415, "unsupported_audio", "Referenced external media is unsupported.")


def decode_audio(source: BinaryIO, max_duration_seconds: int) -> DecodedAudio:
    limit = max_duration_seconds * SAMPLE_RATE
    chunks: list[NDArray[np.int16]] = []
    count = 0

    def collect(frame: av.AudioFrame) -> None:
        nonlocal count
        count += frame.samples
        if count > limit:
            raise APIError(413, "audio_too_long", "Audio exceeds the decoded duration limit.")
        if frame.samples:
            chunks.append(frame.to_ndarray().reshape(-1))

    try:
        # Decode only the uploaded byte stream, even during format probing.
        with av.open(source, mode="r", io_open=_reject_secondary_input) as container:
            stream = _audio_stream(container)
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            for packet in container.demux(stream):
                if packet.is_corrupt:
                    raise APIError(
                        422, "invalid_audio", "The recording contains corrupt audio data."
                    )
                for frame in packet.decode():
                    for normalized in resampler.resample(frame):
                        collect(normalized)
            for normalized in resampler.resample(None):
                collect(normalized)
    except (av.FFmpegError, EOFError):
        raise APIError(422, "invalid_audio", "The uploaded audio could not be decoded.") from None

    if not chunks:
        raise APIError(422, "invalid_audio", "The recording has no decodable audio samples.")

    samples = np.concatenate(chunks, dtype=np.float32)
    samples /= 32768.0
    return DecodedAudio(samples)
