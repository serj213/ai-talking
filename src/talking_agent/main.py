from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from talking_agent.application.conversations import ConversationService, LanguageModel
from talking_agent.application.voice import SpeechProvider
from talking_agent.infrastructure.deepgram_speech_provider import DeepgramSpeechProvider
from talking_agent.infrastructure.deepseek_language_model import DeepSeekLanguageModel
from talking_agent.infrastructure.fake_language_model import FakeLanguageModel
from talking_agent.infrastructure.fake_speech_provider import FakeSpeechProvider
from talking_agent.infrastructure.in_memory_conversation_store import (
    InMemoryConversationStore,
)
from talking_agent.infrastructure.openai import (
    OpenAIClient,
    OpenAILanguageModel,
    OpenAISpeechProvider,
)
from talking_agent.settings import AppSettings
from talking_agent.transport.http.conversations import router as conversations_router
from talking_agent.transport.http.generated_contract import VOICE_SCHEMAS, ErrorResponse
from talking_agent.transport.http.health import router as health_router


class TalkingAgentAPI(FastAPI):
    def openapi(self) -> dict[str, Any]:
        schema = super().openapi()
        schema["components"]["schemas"].update(VOICE_SCHEMAS)
        return schema


def create_app(settings: AppSettings | None = None) -> FastAPI:
    settings = settings or AppSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            speech: SpeechProvider = FakeSpeechProvider()
            model: LanguageModel = FakeLanguageModel()
            if settings.speech_provider == "openai" or settings.llm_provider == "openai":
                openai_key = settings.openai_api_key
                if openai_key is None:
                    raise RuntimeError("OpenAI API key is missing")
                openai_client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        base_url="https://api.openai.com/v1",
                        headers={
                            "Authorization": f"Bearer {openai_key.get_secret_value()}",
                            "Accept-Encoding": "identity",
                        },
                        trust_env=False,
                    )
                )
                openai = OpenAIClient(openai_client)
                if settings.speech_provider == "openai":
                    speech = OpenAISpeechProvider(
                        openai, min(10.0, settings.voice_timeout_seconds)
                    )
                if settings.llm_provider == "openai":
                    model = OpenAILanguageModel(
                        openai,
                        settings.llm_timeout_seconds,
                        settings.llm_max_output_tokens,
                    )
            if settings.speech_provider == "deepgram":
                deepgram_client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        base_url=str(settings.deepgram_base_url),
                        timeout=min(10.0, settings.voice_timeout_seconds),
                    )
                )
                deepgram_key = settings.deepgram_api_key
                if deepgram_key is None:
                    raise RuntimeError("Deepgram API key is missing")
                speech = DeepgramSpeechProvider(
                    deepgram_client, deepgram_key.get_secret_value()
                )
            if settings.llm_provider == "deepseek":
                deepseek_client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        base_url=settings.deepseek_base_url,
                        timeout=settings.llm_timeout_seconds,
                    )
                )
                deepseek_key = settings.deepseek_api_key
                if deepseek_key is None:
                    raise RuntimeError("DeepSeek API key is missing")
                model = DeepSeekLanguageModel(
                    deepseek_client,
                    deepseek_key.get_secret_value(),
                    settings.deepseek_model,
                    settings.llm_max_output_tokens,
                )
            app.state.speech_provider = speech
            app.state.voice_timeout = settings.voice_timeout_seconds
            app.state.conversation_service = ConversationService(
                InMemoryConversationStore(), model, settings.llm_max_context_messages
            )
            yield

    app = TalkingAgentAPI(title="Talking Agent API", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, __: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(code="validation_error").model_dump(),
        )

    app.include_router(health_router)
    app.include_router(conversations_router)
    return app


def main() -> None:
    settings = AppSettings()
    app = create_app(settings)
    uvicorn.run(app, host="0.0.0.0", port=8000)
