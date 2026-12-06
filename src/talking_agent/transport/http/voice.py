import base64
import json
from typing import cast

import anyio
from fastapi import Request
from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect
from starlette.types import Receive, Scope, Send

from talking_agent.application.conversations import ConversationService
from talking_agent.application.voice import (
    VOICE_DEADLINE_ERROR,
    InvalidProviderResponse,
    SpeechProvider,
    VoiceReply,
    VoiceStage,
    VoiceTurnError,
    require_voice_budget,
)
from talking_agent.transport.http.generated_contract import ErrorResponse
from talking_agent.transport.http.wav_upload import AudioUploadError, read_wav

FINAL_SEND_GRACE_SECONDS = 0.25


class VoiceMessageResponse(Response):
    media_type = "application/x-ndjson"

    def __init__(
        self, request: Request, service: ConversationService, conversation_id: str
    ) -> None:
        super().__init__(
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
        )
        del self.headers["content-length"]
        self._request = request
        self._service = service
        self._conversation_id = conversation_id
        self._deadline = anyio.current_time() + request.app.state.voice_timeout
        self._speech = cast(SpeechProvider, request.app.state.speech_provider)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            self._service.require_conversation(self._conversation_id)
            with anyio.CancelScope(deadline=self._deadline) as upload_timeout:
                audio = await read_wav(self._request)
            if (
                upload_timeout.cancelled_caught
                or anyio.current_time() >= self._deadline
            ):
                raise TimeoutError
        except ClientDisconnect:
            return
        except LookupError:
            await self._send_upload_error(
                scope, receive, send, 404, "conversation_not_found"
            )
            return
        except AudioUploadError as exc:
            await self._send_upload_error(scope, receive, send, exc.status, exc.code)
            return
        except TimeoutError:
            await self._send_upload_error(scope, receive, send, 408, "upload_timeout")
            return

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(cancel_on_disconnect, receive, tasks.cancel_scope)
            await anyio.lowlevel.checkpoint()
            await self._stream(audio, send)
            tasks.cancel_scope.cancel()

    async def _send_upload_error(
        self, scope: Scope, receive: Receive, send: Send, status: int, code: str
    ) -> None:
        deadline = max(self._deadline, anyio.current_time() + FINAL_SEND_GRACE_SECONDS)
        try:
            with anyio.CancelScope(deadline=deadline):
                await JSONResponse(
                    ErrorResponse(code=code).model_dump(), status_code=status
                )(scope, receive, send)
        except OSError:
            return

    async def _stream(self, audio: bytes, send: Send) -> None:
        stage: VoiceStage = "stt"

        async def progress(next_stage: VoiceStage) -> None:
            nonlocal stage
            require_voice_budget(self._deadline)
            stage = next_stage
            try:
                await send_event(
                    send,
                    encode_event({"type": "status", "stage": stage}),
                    terminal=False,
                )
            except TimeoutError as exc:
                require_voice_budget(self._deadline)
                raise OSError("Voice status send timed out") from exc
            require_voice_budget(self._deadline)

        start_deadline = self._deadline + FINAL_SEND_GRACE_SECONDS
        try:
            with anyio.CancelScope(deadline=start_deadline) as start_timeout:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": self.raw_headers,
                    }
                )
        except OSError:
            return

        now = anyio.current_time()
        if start_timeout.cancelled_caught or now >= start_deadline:
            return
        if now >= self._deadline:
            await self._send_error(
                send, stage, VOICE_DEADLINE_ERROR, deadline=start_deadline
            )
            return

        try:
            with anyio.CancelScope(deadline=self._deadline) as pipeline_timeout:
                prepared = await self._service.reply_voice(
                    self._conversation_id,
                    audio,
                    self._speech,
                    progress,
                    prepare_result,
                    deadline=self._deadline,
                )
        except VoiceTurnError as exc:
            code = exc.code
        except InvalidProviderResponse:
            code = f"{stage}_invalid_response"
        except TimeoutError:
            code = f"{stage}_timeout"
        except OSError:
            return
        except RuntimeError:
            code = f"{stage}_unavailable"
        else:
            if not pipeline_timeout.cancelled_caught:
                await self._send_terminal(send, prepared)
                return
            code = VOICE_DEADLINE_ERROR

        await self._send_error(send, stage, code)

    async def _send_error(
        self, send: Send, stage: VoiceStage, code: str, *, deadline: float | None = None
    ) -> None:
        if anyio.current_time() >= self._deadline:
            code = VOICE_DEADLINE_ERROR
        await self._send_terminal(
            send,
            encode_event({"type": "error", "stage": stage, "code": code}),
            deadline=deadline,
        )

    async def _send_terminal(
        self, send: Send, body: bytes, *, deadline: float | None = None
    ) -> None:
        if deadline is None:
            deadline = max(
                self._deadline, anyio.current_time() + FINAL_SEND_GRACE_SECONDS
            )
        try:
            with anyio.CancelScope(deadline=deadline):
                await send_event(send, body, terminal=True)
        except OSError:
            return


async def cancel_on_disconnect(receive: Receive, scope: anyio.CancelScope) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass
    scope.cancel()


def prepare_result(reply: VoiceReply) -> bytes:
    return encode_event(
        {
            "type": "result",
            "media_type": "audio/wav",
            "audio_base64": base64.b64encode(reply.audio).decode("ascii"),
            "emotion": reply.emotion,
        }
    )


def encode_event(event: dict[str, str]) -> bytes:
    return (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")


async def send_event(send: Send, body: bytes, *, terminal: bool) -> None:
    await send({"type": "http.response.body", "body": body, "more_body": not terminal})
