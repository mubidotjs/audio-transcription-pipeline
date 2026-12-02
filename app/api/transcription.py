import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field

from fastapi import APIRouter, Request
from faster_whisper import WhisperModel
from python_multipart.multipart import parse_options_header
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from app.config import Settings
from app.errors import APIError, internal_error, model_unavailable
from app.schemas import ErrorResponse, TranscriptionResponse
from app.services.transcription import transcribe

router = APIRouter()
logger = logging.getLogger(__name__)


@dataclass
class Runtime:
    model: WhisperModel
    slot: asyncio.Lock = field(default_factory=asyncio.Lock)
    job: asyncio.Task[TranscriptionResponse] | None = None


class CompleteMultipartParser(MultiPartParser):
    complete = False

    def on_end(self) -> None:
        self.complete = True


async def read_form(request: Request, limit: int) -> FormData:
    media_type, _ = parse_options_header(request.headers.get("content-type"))
    if media_type != b"multipart/form-data":
        raise APIError(422, "invalid_upload", "Send one file using multipart/form-data.")

    too_large = APIError(413, "request_too_large", "The multipart request exceeds its byte limit.")
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            length = int(declared)
            if length < 0:
                raise ValueError
        except ValueError:
            raise APIError(422, "invalid_upload", "Invalid Content-Length.") from None
        if length > limit:
            raise too_large

    async def bounded_body() -> AsyncIterator[bytes]:
        count = 0
        async with aclosing(request.stream()) as stream:
            async for chunk in stream:
                count += len(chunk)
                if count > limit:
                    raise too_large
                yield chunk
        # python-multipart does not validate the final delimiter in finalize().
        # Raising in the stream lets Starlette close even incomplete upload spools.
        if not parser.complete:
            raise MultiPartException("Incomplete multipart request.")

    try:
        async with aclosing(bounded_body()) as stream:
            parser = CompleteMultipartParser(request.headers, stream, max_files=1, max_fields=0)
            return await parser.parse()
    except (MultiPartException, ClientDisconnect):
        raise APIError(
            422, "invalid_upload", "The multipart upload is incomplete or invalid."
        ) from None


async def process_upload(
    runtime: Runtime, form: FormData, upload: UploadFile, settings: Settings
) -> TranscriptionResponse:
    try:
        return await asyncio.to_thread(
            transcribe, runtime.model, upload.file, settings.max_duration_seconds
        )
    finally:
        try:
            await form.close()
        finally:
            runtime.job = None
            runtime.slot.release()


def observe_job(task: asyncio.Task[TranscriptionResponse]) -> None:
    if not task.cancelled():
        task.exception()


@router.post(
    "/v1/transcriptions",
    response_model=TranscriptionResponse,
    responses={
        413: {
            "model": ErrorResponse,
            "description": "Request, file or duration limit exceeded",
        },
        415: {"model": ErrorResponse, "description": "Unsupported audio format"},
        422: {"model": ErrorResponse, "description": "Missing, empty or invalid audio"},
        503: {
            "model": ErrorResponse,
            "description": "Model unavailable or processing slot busy",
        },
        500: {"model": ErrorResponse, "description": "Unexpected processing failure"},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {"file": {"type": "string", "format": "binary"}},
                    }
                }
            },
        }
    },
)
async def upload_transcription(request: Request) -> TranscriptionResponse:
    try:
        return await handle_upload(request)
    except APIError:
        raise
    except Exception as exc:  # noqa: BLE001 - Sanitize errors at the HTTP boundary.
        logger.error("Transcription request failed (%s)", type(exc).__name__)
        raise internal_error() from None


async def handle_upload(request: Request) -> TranscriptionResponse:
    runtime: Runtime | None = getattr(request.app.state, "runtime", None)
    if runtime is None:
        raise model_unavailable()
    if runtime.slot.locked():
        raise APIError(
            503,
            "capacity_exhausted",
            "One transcription is already in progress.",
            headers={"Retry-After": "1"},
        )
    # On this event loop, acquiring an unlocked asyncio lock does not yield.
    await runtime.slot.acquire()
    settings: Settings = request.app.state.settings
    form = None
    handed_off = False
    try:
        form = await read_form(request, settings.max_request_bytes)
        upload = form.get("file")
        if not isinstance(upload, UploadFile) or not upload.size:
            raise APIError(422, "invalid_upload", "Provide a non-empty file in the file field.")
        if upload.size > settings.max_audio_bytes:
            raise APIError(413, "file_too_large", "The audio file exceeds its byte limit.")

        job = asyncio.create_task(process_upload(runtime, form, upload, settings))
        runtime.job = job
        job.add_done_callback(observe_job)
        handed_off = True
        # A cancelled HTTP handler must not close a file still in use by its worker.
        return await asyncio.shield(job)
    finally:
        if not handed_off:
            try:
                if form is not None:
                    await form.close()
            finally:
                runtime.slot.release()
