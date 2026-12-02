from typing import Annotated, Self

from pydantic import BaseModel, Field, model_validator

Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Segment(BaseModel):
    start_seconds: Seconds
    end_seconds: Seconds
    text: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def validate_range(self) -> Self:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("A segment must have positive duration.")
        return self


class TranscriptionResponse(BaseModel):
    model: str
    language: str | None
    language_probability: Probability | None
    duration_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    processing_seconds: Seconds
    text: str
    segments: list[Segment]

    @model_validator(mode="after")
    def validate_timeline(self) -> Self:
        previous_end = 0.0
        for segment in self.segments:
            if (
                segment.start_seconds < previous_end
                or segment.end_seconds > self.duration_seconds
            ):
                raise ValueError(
                    "Segments must be ordered and fit within the audio duration."
                )
            previous_end = segment.end_seconds
        return self


class HealthResponse(BaseModel):
    status: str
    model: str


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
