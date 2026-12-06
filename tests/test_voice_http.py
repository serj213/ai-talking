import asyncio
import base64
import io
import json
import struct
import wave
from collections import deque
from types import SimpleNamespace

import anyio
import pytest
from fastapi.testclient import TestClient

from talking_agent.application.voice import InvalidProviderResponse
from talking_agent.main import create_app
from talking_agent.settings import AppSettings
from talking_agent.transport.http import voice as voice_transport


def make_wav(frames: int = 160, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


def voice_path(conversation_id: str) -> str:
    return f"/v1/conversations/{conversation_id}/voice-messages"


def test_voice_result_uses_playable_audio_and_stores_context() -> None:
    app = create_app(AppSettings(_env_file=None))
    with TestClient(app) as client:
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        client.post(
            f"/v1/conversations/{conversation}/messages", json={"text": "Hello"}
        )
        response = client.post(
            voice_path(conversation),
            content=make_wav(),
            headers={"Content-Type": "audio/wav"},
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "application/x-ndjson"
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-accel-buffering"] == "no"
        *statuses, result = (json.loads(line) for line in response.text.splitlines())
        assert statuses == [
            {"type": "status", "stage": "stt"},
            {"type": "status", "stage": "llm"},
            {"type": "status", "stage": "tts"},
        ]
        assert result["type"] == "result"
        assert result["media_type"] == "audio/wav"
        assert result["emotion"] == "neutral"
        with wave.open(
            io.BytesIO(base64.b64decode(result["audio_base64"], validate=True))
        ) as audio:
            assert (
                audio.getnchannels(),
                audio.getsampwidth(),
                audio.getframerate(),
            ) == (1, 2, 24000)
            frames = audio.getnframes()
            samples = audio.readframes(frames)
            assert len(samples) == 2 * frames
            assert frames >= audio.getframerate()
            peak = max(abs(sample) for (sample,) in struct.iter_unpack("<h", samples))
            assert peak >= 1000

        client.post(
            f"/v1/conversations/{conversation}/messages", json={"text": "How are you?"}
        )
        model = app.state.conversation_service._language_model
        assert model.requests[1].voice is True
        assert [message.content for message in model.requests[1].messages[1:]][:2] == [
            "Hello",
            "This is a fake reply.",
        ]
        assert [message.content for message in model.requests[2].messages[1:]][2:4] == [
            model.requests[1].messages[-1].content,
            "This is a fake reply.",
        ]


@pytest.mark.parametrize(
    ("media_type", "body", "code", "status"),
    [
        ("audio/mpeg", make_wav(), "unsupported_audio_format", 415),
        ("audio/wav", make_wav(rate=8000), "invalid_audio", 422),
        ("audio/wav", make_wav()[:-1], "invalid_audio", 422),
        (
            "audio/wav",
            make_wav()[:40] + struct.pack("<I", 2) + make_wav()[44:],
            "invalid_audio",
            422,
        ),
        ("audio/wav", make_wav(frames=0), "invalid_audio", 422),
        ("audio/wav", make_wav(frames=480001), "audio_too_long", 422),
        ("audio/wav", b"x" * (1024 * 1024 + 1), "audio_too_large", 413),
    ],
    ids=[
        "media",
        "rate",
        "truncated",
        "false-chunk-size",
        "empty",
        "duration",
        "bytes",
    ],
)
def test_voice_upload_validation(media_type, body, code, status) -> None:
    with TestClient(create_app(AppSettings(_env_file=None))) as client:
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        response = client.post(
            voice_path(conversation),
            content=(body[i : i + 4096] for i in range(0, len(body), 4096)),
            headers={"Content-Type": media_type, "Content-Length": "1"},
        )

    assert response.status_code == status
    assert response.json() == {"code": code}


def test_unknown_conversation_receives_json_error() -> None:
    app = create_app(AppSettings(_env_file=None))
    speech = ControlledSpeech()
    with TestClient(app) as client:
        app.state.speech_provider = speech
        response = client.post(
            voice_path("missing"),
            content=make_wav(),
            headers={"Content-Type": "audio/wav"},
        )

    assert response.status_code == 404
    assert response.json() == {"code": "conversation_not_found"}
    assert not speech.calls


class ASGIExchange:
    def __init__(self, conversation, spec, body_complete=True):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.incoming.put_nowait(
            {"type": "http.request", "body": make_wav(), "more_body": not body_complete}
        )
        self.scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": voice_path(conversation),
            "query_string": b"",
            "headers": [(b"content-type", b"audio/wav")],
        }
        self.readers = 0

    async def receive(self):
        self.readers += 1
        try:
            assert self.readers == 1
            return await self.incoming.get()
        finally:
            self.readers -= 1

    async def start(self):
        return await asyncio.wait_for(self.outgoing.get(), 2)

    async def line(self):
        event = await asyncio.wait_for(self.outgoing.get(), 2)
        return json.loads(event["body"])


class ControlledSpeech:
    def __init__(self, block=None, error=None):
        self.calls = deque()
        self.entered = asyncio.Event()
        self.closed = asyncio.Event()
        self.block = block
        self.error = error

    async def call(self, stage):
        self.calls.append(stage)
        if self.block == stage:
            self.entered.set()
            try:
                await asyncio.Future()
            finally:
                self.closed.set()
        if self.error and self.error[0] == stage:
            raise self.error[1]

    async def transcribe(self, audio):
        await self.call("stt")
        return "Good morning"

    async def synthesize(self, text):
        await self.call("tts")
        return make_wav(rate=24000)


@pytest.mark.parametrize(
    ("case", "status", "code"),
    [
        ("missing", 404, "conversation_not_found"),
        ("large", 413, "audio_too_large"),
        ("media", 415, "unsupported_audio_format"),
        ("invalid", 422, "invalid_audio"),
    ],
)
def test_upload_error_survives_temporary_send_backpressure(case, status, code):
    async def scenario():
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=1))
        async with app.router.lifespan_context(app):
            conversation = await app.state.conversation_service.create()
            exchange = ASGIExchange(
                "missing" if case == "missing" else conversation, "2.4"
            )
            if case == "large":
                exchange.incoming.get_nowait()
                exchange.incoming.put_nowait(
                    {"type": "http.request", "body": b"x" * (1024 * 1024 + 1)}
                )
            elif case == "media":
                exchange.scope["headers"] = [(b"content-type", b"audio/mpeg")]
            elif case == "invalid":
                exchange.incoming.get_nowait()
                exchange.incoming.put_nowait({"type": "http.request", "body": b"bad"})

            async def send(message):
                if message["type"] == "http.response.start":
                    await asyncio.sleep(0.4)
                await exchange.outgoing.put(message)

            await app(exchange.scope, exchange.receive, send)
            start = exchange.outgoing.get_nowait()
            assert start["status"] == status
            assert (b"content-type", b"application/json") in start["headers"]
            assert json.loads(exchange.outgoing.get_nowait()["body"]) == {"code": code}
            assert exchange.outgoing.empty()

    asyncio.run(scenario())


def test_upload_error_start_and_body_share_final_send_budget(monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        clock = loop.time()
        monkeypatch.setattr(loop, "time", lambda: clock)
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=0.05))
        async with app.router.lifespan_context(app):
            exchange = ASGIExchange("missing", "2.4")
            attempted = []

            async def send(message):
                nonlocal clock
                attempted.append(message["type"])
                clock += 0.20 if message["type"] == "http.response.start" else 0.10
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                await exchange.outgoing.put(message)

            await app(exchange.scope, exchange.receive, send)
            assert attempted == ["http.response.start", "http.response.body"]
            assert exchange.outgoing.get_nowait()["status"] == 404
            assert exchange.outgoing.empty()

    asyncio.run(scenario())


def test_upload_timeout_response_uses_final_grace():
    async def scenario():
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=0.03))
        async with app.router.lifespan_context(app):
            conversation = await app.state.conversation_service.create()
            exchange = ASGIExchange(conversation, "2.4", body_complete=False)

            async def send(message):
                if message["type"] == "http.response.start":
                    await asyncio.sleep(0.1)
                await exchange.outgoing.put(message)

            await app(exchange.scope, exchange.receive, send)
            assert exchange.outgoing.get_nowait()["status"] == 408
            assert json.loads(exchange.outgoing.get_nowait()["body"]) == {
                "code": "upload_timeout"
            }
            assert exchange.outgoing.empty()
            assert exchange.readers == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("disconnect_at", ["http.response.start", "http.response.body"])
def test_upload_error_send_disconnect_stops_without_retry(disconnect_at):
    async def scenario():
        app = create_app(AppSettings(_env_file=None))
        async with app.router.lifespan_context(app):
            exchange = ASGIExchange("missing", "2.4")
            attempted = []

            async def send(message):
                attempted.append(message["type"])
                if message["type"] == disconnect_at:
                    raise OSError("disconnected")

            await app(exchange.scope, exchange.receive, send)
            assert attempted == (
                ["http.response.start"]
                if disconnect_at == "http.response.start"
                else ["http.response.start", "http.response.body"]
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize("stage", ["upload", "stt", "lock", "llm", "tts"])
def test_voice_disconnect_cancels_pipeline_and_leaves_history_empty(
    spec, stage
) -> None:
    async def scenario():
        app = create_app(AppSettings(_env_file=None))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            language_model = service._language_model
            speech = ControlledSpeech(block=stage)
            app.state.speech_provider = speech
            if stage == "llm":
                language_model._block_first_reply = True
            conversation = await service.create()
            if stage == "lock":
                await service._locks[conversation].acquire()
            exchange = ASGIExchange(conversation, spec, body_complete=stage != "upload")
            task = asyncio.create_task(
                app(exchange.scope, exchange.receive, exchange.outgoing.put)
            )
            if stage != "upload":
                assert (await exchange.start())["status"] == 200
                for expected in ("stt", "llm", "tts"):
                    assert await exchange.line() == {
                        "type": "status",
                        "stage": expected,
                    }
                    if stage == expected or (stage == "lock" and expected == "llm"):
                        break
                if stage != "lock":
                    entered = (
                        language_model.first_request_started
                        if stage == "llm"
                        else speech.entered
                    )
                    await asyncio.wait_for(entered.wait(), 2)
            exchange.incoming.put_nowait({"type": "http.disconnect"})
            await asyncio.wait_for(task, 2)
            assert exchange.outgoing.empty()
            assert exchange.readers == 0
            assert await service._store.get_messages(conversation) == ()
            if stage in ("stt", "tts"):
                assert speech.closed.is_set()
            if stage == "lock":
                service._locks[conversation].release()
            if stage in ("stt", "lock", "upload"):
                assert language_model.requests == []

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("stage", "error", "code"),
    [
        ("stt", TimeoutError("timeout"), "stt_timeout"),
        ("stt", RuntimeError("failed"), "stt_unavailable"),
        ("tts", TimeoutError("timeout"), "tts_timeout"),
        ("tts", RuntimeError("failed"), "tts_unavailable"),
        ("tts", InvalidProviderResponse("invalid PCM"), "tts_invalid_response"),
    ],
)
def test_provider_errors_end_stream_and_leave_history_empty(stage, error, code):
    app = create_app(AppSettings(_env_file=None))
    speech = ControlledSpeech(error=(stage, error))
    with TestClient(app) as client:
        app.state.speech_provider = speech
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        response = client.post(
            voice_path(conversation),
            content=make_wav(),
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200
        assert json.loads(response.text.splitlines()[-1]) == {
            "type": "error",
            "stage": stage,
            "code": code,
        }
        assert list(speech.calls) == (["stt"] if stage == "stt" else ["stt", "tts"])
        if stage == "stt":
            assert app.state.conversation_service._language_model.requests == []
        client.post(
            f"/v1/conversations/{conversation}/messages", json={"text": "Hello"}
        )
        assert (
            len(app.state.conversation_service._language_model.requests[-1].messages)
            == 2
        )


@pytest.mark.parametrize("stage", ["upload", "stt", "lock"])
def test_voice_deadline_covers_upload_and_pipeline(stage):
    async def scenario():
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=0.03))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            conversation = await service.create()
            app.state.speech_provider = ControlledSpeech(block=stage)
            if stage == "lock":
                await service._locks[conversation].acquire()
            exchange = ASGIExchange(
                conversation, "2.4", body_complete=stage != "upload"
            )
            await asyncio.wait_for(
                app(exchange.scope, exchange.receive, exchange.outgoing.put), 2
            )
            if stage == "upload":
                assert (await exchange.start())["status"] == 408
                assert await exchange.line() == {"code": "upload_timeout"}
            else:
                assert (await exchange.start())["status"] == 200
                assert await exchange.line() == {"type": "status", "stage": "stt"}
                if stage == "lock":
                    assert await exchange.line() == {"type": "status", "stage": "llm"}
                assert await exchange.line() == {
                    "type": "error",
                    "stage": "llm" if stage == "lock" else "stt",
                    "code": "voice_deadline_exceeded",
                }
            assert await service._store.get_messages(conversation) == ()
            assert exchange.readers == 0

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("provider_value", "code"),
    [
        ("", "stt_no_speech"),
        ("a" * 1001, "stt_transcript_too_long"),
        (InvalidProviderResponse("bad transcript"), "stt_invalid_response"),
    ],
    ids=["empty", "long", "invalid"],
)
def test_stt_rejects_invalid_transcript_before_llm_and_tts(provider_value, code):
    class Speech(ControlledSpeech):
        async def transcribe(self, audio):
            if isinstance(provider_value, Exception):
                raise provider_value
            return provider_value

    app = create_app(AppSettings(_env_file=None))
    with TestClient(app) as client:
        speech = Speech()
        app.state.speech_provider = speech
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        response = client.post(
            voice_path(conversation),
            content=make_wav(),
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200
        assert [json.loads(line) for line in response.text.splitlines()] == [
            {"type": "status", "stage": "stt"},
            {"type": "error", "stage": "stt", "code": code},
        ]
        assert app.state.conversation_service._language_model.requests == []
        assert not speech.calls


@pytest.mark.parametrize(
    ("provider_value", "code"),
    [
        (RuntimeError("upstream unavailable"), "llm_unavailable"),
        (TimeoutError("upstream timed out"), "llm_timeout"),
        (InvalidProviderResponse("no choices"), "llm_invalid_response"),
        ('{"text":"Hi","emotion":"unknown"}', "llm_invalid_reply"),
        ('{"text":7,"emotion":"happy"}', "llm_invalid_reply"),
        ('{"text":" ","emotion":"happy"}', "llm_invalid_reply"),
        ('{"text":"Hi","emotion":"happy","extra":true}', "llm_invalid_reply"),
        ("Hello!", "llm_invalid_reply"),
        (
            json.dumps(
                {"text": "<speak>**Great!** What's next?</speak>", "emotion": "happy"}
            ),
            "llm_invalid_reply",
        ),
        (
            json.dumps({"text": "<p>Great work!</p>", "emotion": "happy"}),
            "llm_invalid_reply",
        ),
        (
            json.dumps({"text": "Let's try `hello`.", "emotion": "happy"}),
            "llm_invalid_reply",
        ),
        (
            json.dumps({"text": "```python\nprint('hi')\n```", "emotion": "happy"}),
            "llm_invalid_reply",
        ),
        (
            json.dumps({"text": "This is **great**!", "emotion": "happy"}),
            "llm_invalid_reply",
        ),
        (json.dumps({"text": "# Great work", "emotion": "happy"}), "llm_invalid_reply"),
        (
            json.dumps(
                {"text": "[Try this](https://example.com).", "emotion": "happy"}
            ),
            "llm_invalid_reply",
        ),
        (
            json.dumps(
                {
                    "text": "[Learn more](https://en.wikipedia.org/wiki/English_(language)).",
                    "emotion": "encouraging",
                }
            ),
            "llm_invalid_reply",
        ),
        *[
            (json.dumps({"text": text, "emotion": "happy"}), "llm_invalid_reply")
            for text in (
                "[Read [this]](https://example.com/English_(language)).",
                "Learn about English\n===================",
                ">Hello",
                "[English]: https://example.com",
                "| Word | Meaning |\n| --- | --- |\n| Hi | Hello |",
                "Try ~~this~~ instead.",
            )
        ],
        *[
            (json.dumps({"text": text, "emotion": "happy"}), "llm_invalid_reply")
            for text in (
                "Hello\\\nthere.",
                "Hello  \nthere.",
                r"I think \*this\* works.",
                "&ast;&ast;Great&ast;&ast;!",
            )
        ],
    ],
)
def test_llm_rejects_invalid_responses_before_tts(provider_value, code):
    requests = []

    async def generate(request):
        requests.append(request)
        if not request.voice:
            return "Text reply"
        if isinstance(provider_value, Exception):
            raise provider_value
        return provider_value

    app = create_app(AppSettings(_env_file=None))
    with TestClient(app) as client:
        speech = ControlledSpeech()
        service = app.state.conversation_service
        service._language_model.generate = generate
        app.state.speech_provider = speech
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        response = client.post(
            voice_path(conversation),
            content=make_wav(),
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200
        assert [json.loads(line) for line in response.text.splitlines()] == [
            {"type": "status", "stage": "stt"},
            {"type": "status", "stage": "llm"},
            {"type": "error", "stage": "llm", "code": code},
        ]
        assert list(speech.calls) == ["stt"]
        text_response = client.post(
            f"/v1/conversations/{conversation}/messages", json={"text": "Hello"}
        )
        assert text_response.status_code == 200
        assert [message.content for message in requests[-1].messages[1:]] == ["Hello"]


def test_upload_stops_reading_as_soon_as_actual_chunked_audio_exceeds_cap():
    async def scenario():
        app = create_app(AppSettings(_env_file=None))
        async with app.router.lifespan_context(app):
            conversation = await app.state.conversation_service.create()
            exchange = ASGIExchange(conversation, "2.4")
            exchange.scope["headers"].append((b"content-length", b"1"))
            exchange.incoming.get_nowait()
            for chunk in (b"x" * (1024 * 1024), b"x", b"unread"):
                exchange.incoming.put_nowait(
                    {"type": "http.request", "body": chunk, "more_body": True}
                )
            await asyncio.wait_for(
                app(exchange.scope, exchange.receive, exchange.outgoing.put), 2
            )
            assert (await exchange.start())["status"] == 413
            assert await exchange.line() == {"code": "audio_too_large"}
            assert exchange.incoming.qsize() == 1

    asyncio.run(scenario())


def test_voice_and_text_use_one_lock_through_tts_and_commit_in_order():
    class Speech(ControlledSpeech):
        def __init__(self):
            super().__init__()
            self.allow_tts = asyncio.Event()

        async def synthesize(self, text):
            self.entered.set()
            await self.allow_tts.wait()
            return await super().synthesize(text)

    async def scenario():
        app = create_app(AppSettings(_env_file=None))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            conversation = await service.create()
            speech = Speech()
            app.state.speech_provider = speech
            exchange = ASGIExchange(conversation, "2.4")
            voice_task = asyncio.create_task(
                app(exchange.scope, exchange.receive, exchange.outgoing.put)
            )
            await asyncio.wait_for(speech.entered.wait(), 2)
            assert await service._store.get_messages(conversation) == ()
            assert (await exchange.start())["status"] == 200
            assert [await exchange.line() for _ in range(3)] == [
                {"type": "status", "stage": stage} for stage in ("stt", "llm", "tts")
            ]

            text_started = asyncio.Event()

            async def reply():
                text_started.set()
                return await service.reply(conversation, "Text turn.")

            text_task = asyncio.create_task(reply())
            await asyncio.wait_for(text_started.wait(), 2)
            assert len(service._language_model.requests) == 1
            speech.allow_tts.set()
            await asyncio.wait_for(asyncio.gather(voice_task, text_task), 2)
            assert (await exchange.line())["type"] == "result"
            assert [
                message.content
                for message in service._language_model.requests[-1].messages[1:]
            ] == [
                "Good morning",
                "This is a fake reply.",
                "Text turn.",
            ]

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["backpressure", "disconnect"])
@pytest.mark.parametrize("blocked_event", ["start", "status", "result", "error"])
def test_failed_send_stops_once_and_cleans_up_asgi_tasks(failure, blocked_event):
    async def scenario():
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=0.05))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            conversation = await service.create()
            speech = ControlledSpeech(
                error=("tts", RuntimeError("unavailable"))
                if blocked_event == "error"
                else None
            )
            app.state.speech_provider = speech
            exchange = ASGIExchange(conversation, "2.4")
            attempted = []
            delivered = []
            stalled_before_terminal = (
                failure == "backpressure" and blocked_event == "status"
            )

            async def send(message):
                kind = (
                    "start"
                    if message["type"] == "http.response.start"
                    else json.loads(message["body"])["type"]
                )
                attempted.append(kind)
                if kind == blocked_event or (
                    stalled_before_terminal and kind == "error"
                ):
                    if failure == "disconnect":
                        raise OSError("connection closed")
                    await asyncio.Future()
                delivered.append(kind)

            await asyncio.wait_for(app(exchange.scope, exchange.receive, send), 2)
            if stalled_before_terminal:
                assert attempted == ["start", "status", "error"]
                assert delivered == ["start"]
            else:
                assert attempted[-1] == blocked_event
            assert attempted.count(blocked_event) == 1
            assert exchange.readers == 0
            messages = await service._store.get_messages(conversation)
            assert len(messages) == (2 if blocked_event == "result" else 0)
            if blocked_event in ("start", "status"):
                assert not speech.calls

    asyncio.run(scenario())


def test_voice_accepts_exactly_thirty_seconds_with_a_padded_metadata_chunk():
    audio = make_wav(frames=480000)
    metadata = struct.pack("<4sI", b"JUNK", 1) + b"x\x00"
    audio = (
        audio[:4]
        + struct.pack("<I", len(audio) - 8 + len(metadata))
        + audio[8:12]
        + metadata
        + audio[12:]
    )
    with TestClient(create_app(AppSettings(_env_file=None))) as client:
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        response = client.post(
            voice_path(conversation),
            content=audio,
            headers={"Content-Type": "audio/wav"},
        )

    assert response.status_code == 200
    assert json.loads(response.text.splitlines()[-1])["type"] == "result"


def test_disconnect_already_waiting_after_upload_cannot_commit_a_fast_fake_turn():
    async def scenario():
        app = create_app(AppSettings(_env_file=None))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            conversation = await service.create()
            exchange = ASGIExchange(conversation, "2.4")
            exchange.incoming.put_nowait({"type": "http.disconnect"})
            await asyncio.wait_for(
                app(exchange.scope, exchange.receive, exchange.outgoing.put), 2
            )
            assert exchange.outgoing.empty()
            assert await service._store.get_messages(conversation) == ()
            assert exchange.readers == 0

    asyncio.run(scenario())


def test_disconnect_waits_for_asynchronous_provider_cleanup():
    class Speech(ControlledSpeech):
        async def transcribe(self, audio):
            self.entered.set()
            try:
                await asyncio.Future()
            finally:
                with anyio.CancelScope(shield=True):
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    self.closed.set()

    async def scenario():
        app = create_app(AppSettings(_env_file=None))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            conversation = await service.create()
            speech = Speech()
            app.state.speech_provider = speech
            exchange = ASGIExchange(conversation, "2.4")
            task = asyncio.create_task(
                app(exchange.scope, exchange.receive, exchange.outgoing.put)
            )
            await asyncio.wait_for(speech.entered.wait(), 2)
            exchange.incoming.put_nowait({"type": "http.disconnect"})
            await asyncio.wait_for(task, 2)
            assert speech.closed.is_set()
            assert await service._store.get_messages(conversation) == ()

    asyncio.run(scenario())


def test_result_framing_crossing_deadline_returns_terminal_error_without_saving(
    monkeypatch,
):
    async def scenario():
        loop = asyncio.get_running_loop()
        real_time = loop.time
        elapsed = 0.0

        def encode(audio):
            nonlocal elapsed
            elapsed += 35.0
            return base64.b64encode(audio)

        monkeypatch.setattr(loop, "time", lambda: real_time() + elapsed)
        monkeypatch.setattr(
            voice_transport, "base64", SimpleNamespace(b64encode=encode)
        )
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=30))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            conversation = await service.create()
            exchange = ASGIExchange(conversation, "2.4")
            await app(exchange.scope, exchange.receive, exchange.outgoing.put)
            assert (await exchange.start())["status"] == 200
            for stage in ("stt", "llm", "tts"):
                assert await exchange.line() == {"type": "status", "stage": stage}
            terminals = []
            while not exchange.outgoing.empty():
                terminals.append(json.loads(exchange.outgoing.get_nowait()["body"]))
            history = await service._store.get_messages(conversation)
            assert (terminals, history) == (
                [{"type": "error", "stage": "tts", "code": "voice_deadline_exceeded"}],
                (),
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_disconnect_respects_shield_during_provider_cleanup(spec):
    async def scenario():
        release_cleanup = asyncio.Event()
        disconnect_read = asyncio.Event()

        class Speech(ControlledSpeech):
            async def transcribe(self, audio):
                with anyio.CancelScope(shield=True):
                    self.entered.set()
                    await release_cleanup.wait()
                    self.closed.set()
                await anyio.lowlevel.checkpoint()
                return "Good morning"

        app = create_app(AppSettings(_env_file=None))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            conversation = await service.create()
            speech = Speech()
            app.state.speech_provider = speech
            exchange = ASGIExchange(conversation, spec)

            async def receive():
                event = await exchange.receive()
                if event["type"] == "http.disconnect":
                    disconnect_read.set()
                return event

            task = asyncio.create_task(
                app(exchange.scope, receive, exchange.outgoing.put)
            )
            await asyncio.wait_for(speech.entered.wait(), 2)
            exchange.incoming.put_nowait({"type": "http.disconnect"})
            await asyncio.wait_for(disconnect_read.wait(), 2)
            release_cleanup.set()
            await asyncio.wait_for(task, 2)
            assert speech.closed.is_set()
            assert await service._store.get_messages(conversation) == ()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "text",
    [
        "It's 3 * 4—‘twelve’ (not thirteen). Is 5 < 7?",
        "Hello!\nHow are you?\n\nShall we start?",
    ],
)
def test_llm_spoken_text_accepts_ordinary_punctuation(text):
    from talking_agent.application.voice import VoiceModelReply

    reply = VoiceModelReply.model_validate_json(
        json.dumps({"text": text, "emotion": "happy"})
    )
    assert reply.text == text


def test_result_send_is_attempted_if_deadline_crosses_as_history_commits(monkeypatch):
    async def scenario():
        loop = asyncio.get_running_loop()
        real_time = loop.time
        elapsed = 0.0
        monkeypatch.setattr(loop, "time", lambda: real_time() + elapsed)
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=30))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            store = service._store
            append = store.append

            async def append_then_advance_clock(conversation, messages):
                nonlocal elapsed
                await append(conversation, messages)
                elapsed += 35.0

            monkeypatch.setattr(store, "append", append_then_advance_clock)
            conversation = await service.create()
            exchange = ASGIExchange(conversation, "2.4")
            attempted = []

            async def send(message):
                if not message.get("more_body", True):
                    attempted.append(json.loads(message["body"])["type"])
                    await anyio.sleep_forever()

            await app(exchange.scope, exchange.receive, send)
            assert attempted == ["result"]
            assert len(await store.get_messages(conversation)) == 2
            assert exchange.readers == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_result_reaches_connected_client_after_temporary_backpressure(
    spec, monkeypatch
):
    async def scenario():
        loop = asyncio.get_running_loop()
        clock = loop.time()
        monkeypatch.setattr(loop, "time", lambda: clock)

        class Speech(ControlledSpeech):
            async def synthesize(self, text):
                nonlocal clock
                clock += 0.060
                return await super().synthesize(text)

        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=0.100))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            app.state.speech_provider = Speech()
            conversation = await service.create()
            exchange = ASGIExchange(conversation, spec)

            async def send(message):
                nonlocal clock
                if not message.get("more_body", True):
                    clock += 0.070
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                await exchange.outgoing.put(message)

            await app(exchange.scope, exchange.receive, send)
            assert exchange.outgoing.get_nowait()["status"] == 200
            statuses = [
                json.loads(exchange.outgoing.get_nowait()["body"]) for _ in range(3)
            ]
            assert statuses == [
                {"type": "status", "stage": stage} for stage in ("stt", "llm", "tts")
            ]
            assert len(await service._store.get_messages(conversation)) == 2
            assert exchange.outgoing.qsize() == 1
            terminal = exchange.outgoing.get_nowait()
            assert not terminal["more_body"]
            assert json.loads(terminal["body"])["type"] == "result"

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize("expired_after", ["stt", "llm", "history_read", "tts"])
def test_voice_does_not_start_provider_after_monotonic_deadline(
    spec, expired_after, monkeypatch
):
    async def scenario():
        loop = asyncio.get_running_loop()
        clock = loop.time()
        monkeypatch.setattr(loop, "time", lambda: clock)
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=0.05))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            store = service._store
            read_history = store.get_messages
            speech = ControlledSpeech()
            app.state.speech_provider = speech
            conversation = await service.create()
            exchange = ASGIExchange(conversation, spec)

            async def get_messages(conversation_id):
                nonlocal clock
                history = await read_history(conversation_id)
                clock += 0.076
                return history

            if expired_after == "history_read":
                monkeypatch.setattr(store, "get_messages", get_messages)

            async def send(message):
                nonlocal clock
                await exchange.outgoing.put(message)
                if (
                    message.get("more_body")
                    and json.loads(message["body"])["stage"] == expired_after
                ):
                    clock += 0.076

            await app(exchange.scope, exchange.receive, send)
            expected_stage = "llm" if expired_after == "history_read" else expired_after
            assert exchange.outgoing.get_nowait()["status"] == 200
            events = []
            while not exchange.outgoing.empty():
                events.append(json.loads(exchange.outgoing.get_nowait()["body"]))
            assert events[-1] == {
                "type": "error",
                "stage": expected_stage,
                "code": "voice_deadline_exceeded",
            }
            assert events[-2] == {"type": "status", "stage": expected_stage}
            assert (
                list(speech.calls),
                len(service._language_model.requests),
                await read_history(conversation),
            ) == (
                [] if expected_stage == "stt" else ["stt"],
                int(expected_stage == "tts"),
                (),
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_status_send_timing_out_delivers_terminal_when_client_recovers(
    spec, monkeypatch
):
    async def scenario():
        loop = asyncio.get_running_loop()
        clock = loop.time()
        monkeypatch.setattr(loop, "time", lambda: clock)
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=0.05))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            speech = ControlledSpeech()
            app.state.speech_provider = speech
            conversation = await service.create()
            exchange = ASGIExchange(conversation, spec)
            attempted = []

            async def send(message):
                nonlocal clock
                if message["type"] == "http.response.body":
                    event = json.loads(message["body"])
                    attempted.append(event["type"])
                    if event["type"] == "status":
                        clock += 0.076
                        await asyncio.sleep(0)
                        await asyncio.sleep(0)
                await exchange.outgoing.put(message)

            await app(exchange.scope, exchange.receive, send)
            assert exchange.outgoing.get_nowait()["status"] == 200
            assert attempted == ["status", "error"]
            terminal = exchange.outgoing.get_nowait()
            assert not terminal["more_body"]
            assert json.loads(terminal["body"]) == {
                "type": "error",
                "stage": "stt",
                "code": "voice_deadline_exceeded",
            }
            assert exchange.outgoing.empty()
            assert exchange.readers == 0
            assert not speech.calls
            assert await service._store.get_messages(conversation) == ()

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_disconnect_while_sending_status_does_not_attempt_terminal(spec):
    async def scenario():
        app = create_app(AppSettings(_env_file=None))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            speech = ControlledSpeech()
            app.state.speech_provider = speech
            conversation = await service.create()
            exchange = ASGIExchange(conversation, spec)
            status_started = asyncio.Event()
            attempted = []

            async def send(message):
                if message["type"] == "http.response.body":
                    event = json.loads(message["body"])
                    attempted.append(event["type"])
                    if event["type"] == "status":
                        status_started.set()
                        await anyio.sleep_forever()
                await exchange.outgoing.put(message)

            task = asyncio.create_task(app(exchange.scope, exchange.receive, send))
            await asyncio.wait_for(status_started.wait(), 2)
            exchange.incoming.put_nowait({"type": "http.disconnect"})
            await asyncio.wait_for(task, 2)
            assert attempted == ["status"]
            assert exchange.outgoing.get_nowait()["status"] == 200
            assert exchange.readers == 0
            assert not speech.calls
            assert await service._store.get_messages(conversation) == ()

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
@pytest.mark.parametrize(
    ("terminal_pause", "terminal_delivered"), [(0.100, True), (0.240, False)]
)
def test_slow_response_start_uses_one_absolute_grace_window(
    spec, terminal_pause, terminal_delivered, monkeypatch
):
    async def scenario():
        loop = asyncio.get_running_loop()
        clock = loop.time()
        monkeypatch.setattr(loop, "time", lambda: clock)
        app = create_app(AppSettings(_env_file=None, voice_timeout_seconds=0.05))
        async with app.router.lifespan_context(app):
            service = app.state.conversation_service
            speech = ControlledSpeech()
            app.state.speech_provider = speech
            conversation = await service.create()
            exchange = ASGIExchange(conversation, spec)
            attempted = []

            async def send(message):
                nonlocal clock
                if message["type"] == "http.response.start":
                    attempted.append("start")
                    clock += 0.076
                else:
                    attempted.append(json.loads(message["body"])["type"])
                    clock += terminal_pause
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                await exchange.outgoing.put(message)

            await app(exchange.scope, exchange.receive, send)
            assert attempted == ["start", "error"]
            assert exchange.outgoing.get_nowait()["status"] == 200
            if terminal_delivered:
                terminal = exchange.outgoing.get_nowait()
                assert not terminal["more_body"]
                assert json.loads(terminal["body"]) == {
                    "type": "error",
                    "stage": "stt",
                    "code": "voice_deadline_exceeded",
                }
            assert exchange.outgoing.empty()
            assert exchange.readers == 0
            assert not speech.calls
            assert not service._language_model.requests
            assert await service._store.get_messages(conversation) == ()

    asyncio.run(scenario())
