from fastapi import Request
from fastapi.responses import JSONResponse

from app.schemas import ErrorDetail, ErrorResponse


class APIError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.detail = ErrorDetail(code=code, message=message)
        self.headers = headers


async def handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(error=exc.detail).model_dump(),
        headers=exc.headers,
    )


def internal_error() -> APIError:
    return APIError(500, "internal_error", "Transcription could not be completed.")


def model_unavailable() -> APIError:
    return APIError(503, "model_unavailable", "The transcription model is unavailable.")
