import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from faster_whisper import WhisperModel

from app.api.transcription import Runtime, router
from app.config import MODEL_ID, Settings
from app.errors import APIError, handle_api_error, model_unavailable
from app.schemas import ErrorResponse, HealthResponse
from app.services.transcription import load_model


def create_app(
    settings: Settings | None = None,
    model_loader: Callable[[Settings], WhisperModel] = load_model,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = (
            settings if settings is not None else Settings.from_environment()
        )
        model = await asyncio.to_thread(model_loader, app.state.settings)
        runtime = Runtime(model)
        app.state.runtime = runtime
        try:
            yield
        finally:
            app.state.runtime = None
            if runtime.job is not None:
                await asyncio.shield(
                    asyncio.gather(runtime.job, return_exceptions=True)
                )

    app = FastAPI(
        title="Audio Transcription Pipeline",
        version="1.0.0",
        lifespan=lifespan,
        swagger_ui_parameters={"tryItOutEnabled": True},
    )
    app.add_exception_handler(APIError, handle_api_error)

    @app.get("/health", responses={503: {"model": ErrorResponse}})
    async def health(request: Request) -> HealthResponse:
        if getattr(request.app.state, "runtime", None) is None:
            raise model_unavailable()
        return HealthResponse(status="ok", model=MODEL_ID)

    app.include_router(router)
    return app


app = create_app()
