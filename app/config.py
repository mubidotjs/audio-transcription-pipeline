from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIB = 1024 * 1024
SAMPLE_RATE = 16_000
MODEL_ID = "Systran/faster-whisper-base"


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_cache: Path = PROJECT_ROOT / ".local-models"
    max_audio_bytes: Annotated[int, Field(gt=0)] = 25 * MIB
    max_request_bytes: Annotated[int, Field(gt=0)] = 26 * MIB
    max_duration_seconds: Annotated[int, Field(gt=0)] = 300

    @model_validator(mode="after")
    def request_limit_includes_multipart_overhead(self) -> Self:
        if self.max_request_bytes <= self.max_audio_bytes:
            raise ValueError("The request byte limit must exceed the audio byte limit.")
        return self

    @classmethod
    def from_environment(cls) -> Self:
        from os import environ

        return cls.model_validate(
            {
                name: environ[key]
                for name in cls.model_fields
                if (key := f"ATP_{name.upper()}") in environ
            }
        )
