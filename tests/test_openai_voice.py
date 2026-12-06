import base64
import io
import json
import wave
from email import policy
from email.parser import BytesParser

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient

from talking_agent.infrastructure.openai import MAX_AUDIO_PCM_BYTES, OpenAIClient
from talking_agent.infrastructure.wav_audio import encode_wav
from talking_agent.main import create_app
from talking_agent.settings import AppSettings

PCM = b"\x00\x01\x02\x03"
REPLY = "That's a great choice. What did you do there?"


def completion(message, finish_reason="stop"):
    return httpx.Response(
        200,
        json={"choices": [{"finish_reason": finish_reason, "message": message}]},
    )


@pytest.fixture
def openai_transport(monkeypatch):
    clients = []
    async_client = httpx.AsyncClient

    def install(handler):
        def create_client(**kwargs):
            client = async_client(transport=httpx.MockTransport(handler), **kwargs)
            clients.append(client)
            return client

        monkeypatch.setattr(httpx, "AsyncClient", create_client)
        return clients

    return install


@pytest.mark.parametrize(
    ("reply", "spoken"),
    [
        (REPLY, " \tThat’s a great choice.\t  What did you do there?  "),
        (
            "I saw twenty-five penguins in minus five degrees.",
            "I saw twenty-five penguins in minus five degrees.",
        ),
        ("Try saying café.", "Try saying cafe\u0301."),
        ("What happened?\n\nTell me more.", "What happened? \n\nTell  me more."),
        ("I saw twenty‐five penguins.", "I saw twenty‑five penguins."),
    ],
)
def test_openai_voice_reads_context_and_returns_playable_speech(
    openai_transport, reply, spoken
):
    requests = []
    transcriptions = iter(["I went to Paris.", "I visited a museum."])
    upload = encode_wav(PCM, 16000)

    def handler(request):
        assert request.method == "POST"
        assert request.url.host == "api.openai.com"
        assert request.url.scheme == "https"
        assert request.headers["Authorization"] == "Bearer test-key"
        assert request.headers["Accept-Encoding"] == "identity"
        requests.append(request)
        if request.url.path == "/v1/audio/transcriptions":
            assert request.extensions["timeout"]["read"] == 10
            mime = (
                f"Content-Type: {request.headers['Content-Type']}\r\n\r\n".encode()
                + request.content
            )
            parts = {
                part.get_param("name", header="Content-Disposition"): part
                for part in BytesParser(policy=policy.default)
                .parsebytes(mime)
                .iter_parts()
            }
            assert parts["model"].get_payload() == "gpt-transcribe"
            assert parts["file"].get_filename() == "utterance.wav"
            assert parts["file"].get_content_type() == "audio/wav"
            assert parts["file"].get_payload(decode=True) == upload
            return httpx.Response(200, json={"text": next(transcriptions)})

        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["store"] is False
        if payload["model"] == "gpt-5.4-mini":
            assert request.extensions["timeout"]["read"] == 4
            assert payload["reasoning_effort"] == "none"
            assert payload["max_completion_tokens"] == 120
            assert payload["response_format"] == {"type": "json_object"}
            assert "abbreviations" in payload["messages"][0]["content"]
            return completion(
                {"content": json.dumps({"text": reply, "emotion": "happy"})}
            )

        assert payload["model"] == "gpt-audio-1.5"
        assert request.extensions["timeout"]["read"] == 10
        assert payload["modalities"] == ["text", "audio"]
        assert payload["audio"] == {"voice": "alloy", "format": "pcm16"}
        assert payload["max_completion_tokens"] == 1024
        system, user = payload["messages"]
        assert system["role"] == "system"
        assert "never a question to answer" in system["content"]
        assert user["role"] == "user"
        prefix = "Read this script aloud exactly as written: "
        assert user["content"].startswith(prefix)
        assert json.loads(user["content"].removeprefix(prefix)) == {"script": reply}
        return completion(
            {
                "audio": {
                    "data": base64.b64encode(PCM).decode(),
                    "transcript": spoken,
                }
            }
        )

    clients = openai_transport(handler)
    settings = AppSettings(
        _env_file=None,
        SPEECH_PROVIDER="openai",
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="test-key",
        LLM_TIMEOUT_SECONDS=4,
    )
    with TestClient(create_app(settings)) as client:
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        for _ in range(2):
            response = client.post(
                f"/v1/conversations/{conversation}/voice-messages",
                content=upload,
                headers={"Content-Type": "audio/wav"},
            )
            assert response.status_code == 200
            *statuses, result = map(json.loads, response.text.splitlines())
            assert statuses == [
                {"type": "status", "stage": stage} for stage in ("stt", "llm", "tts")
            ]
            assert result["type"] == "result"
            assert result["emotion"] == "happy"
            assert result["media_type"] == "audio/wav"
            with wave.open(
                io.BytesIO(base64.b64decode(result["audio_base64"]))
            ) as audio:
                assert (
                    audio.getnchannels(),
                    audio.getsampwidth(),
                    audio.getframerate(),
                ) == (1, 2, 24000)
                assert audio.readframes(2) == PCM

    assert len(clients) == 1 and clients[0].is_closed
    assert len(requests) == 6
    assert json.loads(requests[4].content)["messages"][1:] == [
        {"role": "user", "content": "I went to Paris."},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "I visited a museum."},
    ]


@pytest.mark.parametrize(
    ("finish_reason", "refusal", "script", "transcript", "data"),
    [
        ("stop", None, REPLY, "I visited the Louvre.", "AAECAw=="),
        (
            "stop",
            None,
            REPLY,
            "That's a great choice. What did you dothere?",
            "AAECAw==",
        ),
        ("stop", None, REPLY, REPLY + " +", "AAECAw=="),
        ("stop", None, "You are coming?", "You are coming.", "AAECAw=="),
        ("stop", None, "You are coming!", "You are coming.", "AAECAw=="),
        ("stop", None, "It ended.", "It ended", "AAECAw=="),
        ("stop", None, "The result was 5².", "The result was 52.", "AAECAw=="),
        ("stop", None, "The result was x².", "The result was x2.", "AAECAw=="),
        ("stop", None, "I counted 5...", "I counted 5.", "AAECAw=="),
        ("stop", None, "It measured 1.5.", "It measured 15.", "AAECAw=="),
        ("stop", None, "It was -5 degrees.", "It was 5 degrees.", "AAECAw=="),
        ("stop", None, "It was - 5 degrees.", "It was 5 degrees.", "AAECAw=="),
        ("stop", None, "It was −5 degrees.", "It was 5 degrees.", "AAECAw=="),
        ("stop", None, "It was −5 degrees.", "It was -5 degrees.", "AAECAw=="),
        ("stop", None, "It was −5 degrees.", "It was minus five degrees.", "AAECAw=="),
        ("stop", None, "It was plus five degrees.", "It was +5 degrees.", "AAECAw=="),
        ("stop", None, "The range is 5–10.", "The range is 5−10.", "AAECAw=="),
        ("stop", None, "Wait—what happened?", "Wait-what happened?", "AAECAw=="),
        ("stop", None, "It draws 50 mW.", "It draws 50 MW.", "AAECAw=="),
        ("stop", None, "I wrote twenty\n\nfive.", "I wrote 25.", "AAECAw=="),
        (
            "stop",
            None,
            "Compare twenty-five−three with ten.",
            "Compare 20−5−3 with 10.",
            "AAECAw==",
        ),
        ("stop", None, "I wrote twenty\n\nfive.", "I wrote twenty five.", "AAECAw=="),
        ("stop", None, "I wrote twenty\nfive.", "I wrote twenty five.", "AAECAw=="),
        ("stop", None, "I wrote twenty\n\nfive.", "I wrote twenty\nfive.", "AAECAw=="),
        ("stop", None, "It was one degree.", "It was 2 degrees.", "AAECAw=="),
        ("stop", None, "I counted five.", "I counted 5.", "AAECAw=="),
        ("stop", None, "I counted 5.", "I counted five.", "AAECAw=="),
        ("stop", None, "I counted twenty-five.", "I counted 25.", "AAECAw=="),
        ("stop", None, "I counted twenty five.", "I counted 25.", "AAECAw=="),
        ("stop", None, "I counted twenty-five.", "I counted twenty five.", "AAECAw=="),
        ("stop", None, "The rate is 1.5%.", "The rate is 1.5 %.", "AAECAw=="),
        (
            "stop",
            None,
            "It measured 1.5 inches.",
            "It measured 1 5 inches.",
            "AAECAw==",
        ),
        ("stop", None, "It measured .5 inches.", "It measured 5 inches.", "AAECAw=="),
        ("stop", None, "It measured -.5 inches.", "It measured .5 inches.", "AAECAw=="),
        ("stop", None, "Five - two is three.", "Five two is three.", "AAECAw=="),
        ("stop", None, "Five – ten can join.", "Five ten can join.", "AAECAw=="),
        ("stop", None, "The ratio is one:five.", "The ratio is one five.", "AAECAw=="),
        ("stop", None, "Let's eat, Grandma!", "Let's eat Grandma!", "AAECAw=="),
        (
            "stop",
            None,
            "The answer was twenty - five.",
            "The answer was twenty five.",
            "AAECAw==",
        ),
        (
            "stop",
            None,
            "Compare twenty−five with fifteen.",
            "Compare 25 with 15.",
            "AAECAw==",
        ),
        (
            "stop",
            None,
            "Please print twenty one-page flyers.",
            "Please print 21-page flyers.",
            "AAECAw==",
        ),
        (
            "stop",
            None,
            "Please print twenty one‐page flyers.",
            "Please print 21-page flyers.",
            "AAECAw==",
        ),
        (
            "stop",
            None,
            "Please print twenty one‑page flyers.",
            "Please print 21-page flyers.",
            "AAECAw==",
        ),
        (
            "stop",
            None,
            "Please print twenty-one-page flyers.",
            "Please print 21-page flyers.",
            "AAECAw==",
        ),
        ("stop", None, "It was a 5% increase.", "It was a 5 increase.", "AAECAw=="),
        ("stop", None, "It was a 5 % increase.", "It was a 5 increase.", "AAECAw=="),
        ("stop", None, "The ratio was 1 : 5.", "The ratio was 1 5.", "AAECAw=="),
        ("stop", None, "I counted 1/5.", "I counted 1 5.", "AAECAw=="),
        (
            "stop",
            None,
            "It measured 5' and 2 inches.",
            "It measured 5 and 2 inches.",
            "AAECAw==",
        ),
        ("stop", None, "Three − two is one.", "Three two is one.", "AAECAw=="),
        ("stop", None, "Let's meet at 1:05.", "Let's meet at 1 05.", "AAECAw=="),
        ("stop", None, "Queue B2 is first.", "Queue B 2 is first.", "AAECAw=="),
        ("length", None, REPLY, REPLY, "AAECAw=="),
        ("stop", "Cannot comply.", REPLY, REPLY, "AAECAw=="),
        ("stop", None, REPLY, REPLY, "invalid!"),
        ("stop", None, REPLY, REPLY, "AA=="),
        ("stop", None, REPLY, REPLY, ""),
        ("stop", None, REPLY, REPLY, None),
    ],
)
def test_openai_rejects_bad_synthesis_without_storing_turn(
    openai_transport, finish_reason, refusal, script, transcript, data
):
    requests = []

    def handler(request):
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "I went to Paris."})
        payload = json.loads(request.content)
        requests.append(payload)
        if payload["model"] == "gpt-audio-1.5":
            return completion(
                {
                    "refusal": refusal,
                    "audio": {
                        "data": (
                            data
                            if data is not None
                            else base64.b64encode(
                                bytes(MAX_AUDIO_PCM_BYTES + 2)
                            ).decode()
                        ),
                        "transcript": transcript,
                    },
                },
                finish_reason,
            )
        if "response_format" in payload:
            return completion(
                {"content": json.dumps({"text": script, "emotion": "happy"})}
            )
        return completion({"content": "I can help."})

    openai_transport(handler)
    settings = AppSettings(
        _env_file=None,
        SPEECH_PROVIDER="openai",
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="test-key",
    )
    with TestClient(create_app(settings)) as client:
        path = (
            "/v1/conversations/"
            + client.post("/v1/conversations").json()["conversation_id"]
        )
        response = client.post(
            path + "/voice-messages",
            content=encode_wav(PCM, 16000),
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200
        assert list(map(json.loads, response.text.splitlines())) == [
            *[{"type": "status", "stage": stage} for stage in ("stt", "llm", "tts")],
            {"type": "error", "stage": "tts", "code": "tts_invalid_response"},
        ]
        assert client.post(path + "/messages", json={"text": "Hello"}).json() == {
            "reply": "I can help."
        }
    assert "response_format" not in requests[-1]
    assert requests[-1]["messages"][1:] == [{"role": "user", "content": "Hello"}]


@pytest.mark.parametrize(
    ("stage", "provider_response", "code"),
    [
        ("stt", lambda: httpx.Response(200, json={"text": "  "}), "stt_no_speech"),
        ("stt", lambda: httpx.Response(200, json={"text": []}), "stt_invalid_response"),
        ("stt", lambda: httpx.Response(200, text="bad media"), "stt_invalid_response"),
        ("stt", lambda: httpx.Response(429), "stt_unavailable"),
        ("stt", httpx.ReadTimeout, "stt_timeout"),
        ("llm", lambda: completion({"content": " "}), "llm_invalid_response"),
        (
            "llm",
            lambda: completion({"content": "{}"}, "length"),
            "llm_invalid_response",
        ),
        ("llm", lambda: completion({"content": "{}"}), "llm_invalid_reply"),
        ("tts", lambda: httpx.Response(500), "tts_unavailable"),
        ("tts", httpx.ReadTimeout, "tts_timeout"),
    ],
)
def test_openai_voice_stops_on_stage_error(
    openai_transport, stage, provider_response, code
):
    requests = []
    stages = ["stt", "llm", "tts"]

    def handler(request):
        current_stage = stages[len(requests)]
        requests.append(request)
        if current_stage == stage:
            if provider_response is httpx.ReadTimeout:
                raise httpx.ReadTimeout("test timeout", request=request)
            return provider_response()
        if current_stage == "stt":
            return httpx.Response(200, json={"text": "I went to Paris."})
        assert current_stage == "llm"
        return completion({"content": json.dumps({"text": REPLY, "emotion": "happy"})})

    openai_transport(handler)
    settings = AppSettings(
        _env_file=None,
        SPEECH_PROVIDER="openai",
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="test-key",
    )
    with TestClient(create_app(settings)) as client:
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        response = client.post(
            f"/v1/conversations/{conversation}/voice-messages",
            content=encode_wav(PCM, 16000),
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200
        completed_stages = stages[: stages.index(stage) + 1]
        assert list(map(json.loads, response.text.splitlines())) == [
            *[{"type": "status", "stage": item} for item in completed_stages],
            {"type": "error", "stage": stage, "code": code},
        ]
        assert len(requests) == len(completed_stages)


def test_openai_voice_times_out_when_completion_trickles(openai_transport):
    closed = False
    chunks_read = 0

    class TrickleStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            nonlocal chunks_read
            content = completion(
                {"content": json.dumps({"text": REPLY, "emotion": "happy"})}
            ).content
            for chunk in (content[:20], content[20:40], content[40:]):
                await anyio.sleep(0.05)
                chunks_read += 1
                yield chunk

        async def aclose(self):
            nonlocal closed
            closed = True

    def handler(request):
        if request.url.path == "/v1/audio/transcriptions":
            return httpx.Response(200, json={"text": "I went to Paris."})
        if json.loads(request.content)["model"] == "gpt-5.4-mini":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                stream=TrickleStream(),
            )
        return completion({"audio": {"transcript": REPLY, "data": "AAECAw=="}})

    openai_transport(handler)
    settings = AppSettings(
        _env_file=None,
        SPEECH_PROVIDER="openai",
        LLM_PROVIDER="openai",
        OPENAI_API_KEY="test-key",
        LLM_TIMEOUT_SECONDS=0.12,
    )
    with TestClient(create_app(settings)) as client:
        conversation = client.post("/v1/conversations").json()["conversation_id"]
        response = client.post(
            f"/v1/conversations/{conversation}/voice-messages",
            content=encode_wav(PCM, 16000),
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200
        assert list(map(json.loads, response.text.splitlines())) == [
            {"type": "status", "stage": "stt"},
            {"type": "status", "stage": "llm"},
            {"type": "error", "stage": "llm", "code": "llm_timeout"},
        ]
    assert chunks_read < 3
    assert closed


def test_openai_client_preserves_external_cancellation():
    async def exercise():
        entered = anyio.Event()
        closed = anyio.Event()

        class PendingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"{"
                entered.set()
                await anyio.sleep_forever()

            async def aclose(self):
                closed.set()

        def handler(request):
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                stream=PendingStream(),
            )

        async def send(client):
            await OpenAIClient(client).post(
                "chat/completions", timeout=5, max_bytes=100
            )
            pytest.fail("The cancelled request completed")

        async with httpx.AsyncClient(
            base_url="https://openai.example", transport=httpx.MockTransport(handler)
        ) as client:
            with anyio.fail_after(2):
                async with anyio.create_task_group() as group:
                    group.start_soon(send, client)
                    await entered.wait()
                    group.cancel_scope.cancel()
        assert closed.is_set()

    anyio.run(exercise)
