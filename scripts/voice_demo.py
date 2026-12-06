import socket
import webbrowser
from contextlib import suppress
from pathlib import Path

import uvicorn
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import HTMLResponse

from talking_agent.main import create_app
from talking_agent.settings import AppSettings


def main() -> None:
    settings = AppSettings()
    app = create_app(settings)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
    speech_description = {
        "fake": "Тестовый режим. После записи прозвучит звуковой сигнал.",
        "deepgram": (
            "Deepgram распознаёт запись и озвучивает текст ответа. "
            "Голос сгенерирован ИИ."
        ),
        "openai": (
            "OpenAI распознаёт запись с микрофона и озвучивает текст ответа. "
            "Голос сгенерирован ИИ."
        ),
    }
    model_description = {
        "fake": "Текст ответа фиксирован.",
        "deepseek": "Текст и контекст диалога отправляются в DeepSeek.",
        "openai": "Текст и контекст диалога отправляются в OpenAI.",
    }
    mode_description = (
        f"{speech_description[settings.speech_provider]} "
        f"{model_description[settings.llm_provider]}"
    )
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    page = page.replace("__VOICE_MODE_DESCRIPTION__", mode_description)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def voice_demo() -> str:
        return page

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        host, port = listener.getsockname()
        url = f"http://{host}:{port}"
        print(f"Голосовой агент открыт по адресу {url}", flush=True)
        webbrowser.open(url)
        with suppress(KeyboardInterrupt):
            uvicorn.Server(uvicorn.Config(app)).run(sockets=[listener])


if __name__ == "__main__":
    main()
