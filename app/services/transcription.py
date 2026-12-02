from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import BinaryIO

import numpy as np
from faster_whisper import WhisperModel

from app.config import MODEL_ID, Settings
from app.schemas import Segment, TranscriptionResponse
from app.services.audio import decode_audio


def load_model(settings: Settings) -> WhisperModel:
    cache = settings.model_cache / f"models--{MODEL_ID.replace('/', '--')}"
    try:
        revision = (cache / "refs" / "main").read_text().strip()
        if len(revision) != 40 or not all(
            char in "0123456789abcdef" for char in revision
        ):
            raise ValueError("invalid cached model revision")
        snapshot = cache / "snapshots" / revision
        required = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
        for filename in required:
            candidate = snapshot / filename
            if not candidate.is_file() or candidate.stat().st_size == 0:
                raise FileNotFoundError(filename)
        return WhisperModel(
            str(snapshot),
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            num_workers=1,
            local_files_only=True,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimeError(
            f"Could not load the cached {MODEL_ID} model from {Path(settings.model_cache)}. "
            "See the README for local model preparation."
        ) from exc


def transcribe(
    model: WhisperModel, source: BinaryIO, max_duration_seconds: int
) -> TranscriptionResponse:
    started = perf_counter()
    audio = decode_audio(source, max_duration_seconds)
    duration = audio.duration_seconds
    segments: list[Segment] = []
    language = None
    probability = None

    if np.any(audio.samples):
        generated, info = model.transcribe(audio.samples, beam_size=5, vad_filter=True)
        previous_end = 0.0
        for segment in generated:
            if not (isfinite(segment.start) and isfinite(segment.end)):
                raise ValueError("Non-finite model timestamps")
            start = max(previous_end, segment.start)
            end = min(duration, segment.end)
            text = segment.text.strip()
            if text and start < end:
                segments.append(
                    Segment(start_seconds=start, end_seconds=end, text=text)
                )
                previous_end = end
        if segments:
            language = info.language
            probability = info.language_probability

    return TranscriptionResponse(
        model=MODEL_ID,
        language=language,
        language_probability=probability,
        duration_seconds=duration,
        processing_seconds=perf_counter() - started,
        text=" ".join(segment.text for segment in segments),
        segments=segments,
    )
