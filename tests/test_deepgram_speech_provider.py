import asyncio
import io
import json
import wave

import httpx
import pytest

from talking_agent.application.voice import InvalidProviderResponse
from talking_agent.infrastructure.deepgram_speech_provider import DeepgramSpeechProvider


def test_deepgram_requests_use_opt_out_and_wrap_pcm_in_exact_wav() -> None:
    async def scenario():
        pcm = bytes.fromhex("3412bafe")
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            assert request.headers["authorization"] == "Token dg-test"
            if request.url.path == "/gateway/v1/listen":
                assert dict(request.url.params) == {
                    "model": "nova-3",
                    "language": "en-US",
                    "smart_format": "true",
                    "mip_opt_out": "true",
                }
                assert request.headers["content-type"] == "audio/wav"
                assert request.content == b"the WAV upload"
                return httpx.Response(
                    200,
                    json={
                        "results": {
                            "channels": [
                                {"alternatives": [{"transcript": "Let's talk."}]}
                            ]
                        },
                    },
                )

            assert request.url.path == "/gateway/v1/speak"
            assert dict(request.url.params) == {
                "model": "aura-2-thalia-en",
                "encoding": "linear16",
                "container": "none",
                "sample_rate": "24000",
                "mip_opt_out": "true",
            }
            assert json.loads(request.content) == {"text": "Hello!"}
            return httpx.Response(
                200, content=pcm, headers={"Content-Type": "audio/l16;rate=24000"}
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="https://api.deepgram.com/gateway",
        ) as client:
            provider = DeepgramSpeechProvider(client, "dg-test")
            assert await provider.transcribe(b"the WAV upload") == "Let's talk."
            audio = await provider.synthesize("Hello!")

        assert calls == ["/gateway/v1/listen", "/gateway/v1/speak"]
        assert len(audio) == 48
        assert int.from_bytes(audio[4:8], "little") == len(audio) - 8
        assert int.from_bytes(audio[40:44], "little") == len(pcm)
        with wave.open(io.BytesIO(audio)) as reader:
            assert (
                reader.getnchannels(),
                reader.getsampwidth(),
                reader.getframerate(),
            ) == (1, 2, 24000)
            assert reader.readframes(reader.getnframes()) == pcm

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("operation", "response", "error"),
    [
        ("transcribe", httpx.Response(503), RuntimeError),
        (
            "transcribe",
            httpx.Response(200, json={"results": {"channels": []}}),
            InvalidProviderResponse,
        ),
        (
            "transcribe",
            httpx.Response(
                200,
                json={
                    "results": {
                        "channels": [
                            {"alternatives": [{"transcript": 5}]},
                        ]
                    }
                },
            ),
            InvalidProviderResponse,
        ),
        (
            "synthesize",
            httpx.Response(200, content=b"xx", headers={"Content-Type": "audio/wav"}),
            InvalidProviderResponse,
        ),
        (
            "synthesize",
            httpx.Response(
                200, content=b"xx", headers={"Content-Type": "audio/l16;rate=16000"}
            ),
            InvalidProviderResponse,
        ),
        (
            "synthesize",
            httpx.Response(
                200, content=b"x", headers={"Content-Type": "audio/l16;rate=24000"}
            ),
            InvalidProviderResponse,
        ),
        (
            "synthesize",
            httpx.Response(
                200, content=b"", headers={"Content-Type": "audio/l16;rate=24000"}
            ),
            InvalidProviderResponse,
        ),
    ],
)
def test_deepgram_rejects_bad_responses(operation, response, error) -> None:
    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: response),
            base_url="https://api.deepgram.com",
        ) as client:
            provider = DeepgramSpeechProvider(client, "dg-test")
            with pytest.raises(error) as raised:
                if operation == "transcribe":
                    await provider.transcribe(b"audio")
                else:
                    await provider.synthesize("Hello!")
            assert type(raised.value) is error

    asyncio.run(scenario())


def test_deepgram_aborts_reading_at_the_output_limit_and_closes_response() -> None:
    class LargeResponse(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            for _ in range(5):
                yield bytes(1024 * 1024)
            pytest.fail("Deepgram response was read beyond its actual body limit")

        async def aclose(self):
            self.closed = True

    async def scenario():
        stream = LargeResponse()
        response = httpx.Response(
            200,
            stream=stream,
            headers={
                "Content-Type": "audio/l16;rate=24000",
                "Content-Length": "1",
            },
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: response),
            base_url="https://api.deepgram.com",
        ) as client:
            with pytest.raises(InvalidProviderResponse):
                await DeepgramSpeechProvider(client, "dg-test").synthesize("Hello!")
        assert stream.closed

    asyncio.run(scenario())


def test_deepgram_maps_transport_timeout() -> None:
    def handler(request):
        raise httpx.ReadTimeout("timeout")

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            base_url="https://api.deepgram.com",
        ) as client:
            with pytest.raises(TimeoutError):
                await DeepgramSpeechProvider(client, "dg-test").transcribe(b"audio")

    asyncio.run(scenario())
