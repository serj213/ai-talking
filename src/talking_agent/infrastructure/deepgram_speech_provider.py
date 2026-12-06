import json
from email.message import Message

import httpx

from talking_agent.application.voice import InvalidProviderResponse
from talking_agent.infrastructure.http_response import read_bounded_response
from talking_agent.infrastructure.wav_audio import encode_wav

MAX_STT_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_TTS_RESPONSE_BYTES = 4 * 1024 * 1024
TTS_SAMPLE_RATE = 24000


class DeepgramSpeechProvider:
    def __init__(self, client: httpx.AsyncClient, api_key: str) -> None:
        self._client = client
        self._headers = {
            "Authorization": f"Token {api_key}",
            "Accept-Encoding": "identity",
        }

    async def transcribe(self, audio: bytes) -> str:
        data = await self._post(
            "/v1/listen",
            params={"model": "nova-3", "language": "en-US", "smart_format": "true"},
            max_bytes=MAX_STT_RESPONSE_BYTES,
            content=audio,
        )
        try:
            transcript = json.loads(data)["results"]["channels"][0]["alternatives"][0][
                "transcript"
            ]
            if not isinstance(transcript, str):
                raise TypeError("Deepgram transcript is not a string")
            transcript.encode("utf-8")
        except (LookupError, TypeError, ValueError, RecursionError) as exc:
            raise InvalidProviderResponse(
                "Deepgram returned an invalid transcript"
            ) from exc
        return transcript

    async def synthesize(self, text: str) -> bytes:
        pcm = await self._post(
            "/v1/speak",
            params={
                "model": "aura-2-thalia-en",
                "encoding": "linear16",
                "container": "none",
                "sample_rate": str(TTS_SAMPLE_RATE),
            },
            max_bytes=MAX_TTS_RESPONSE_BYTES,
            text=text,
        )
        if not pcm or len(pcm) % 2:
            raise InvalidProviderResponse("Deepgram returned incomplete PCM audio")
        return encode_wav(pcm, TTS_SAMPLE_RATE)

    async def _post(
        self,
        path: str,
        *,
        params: dict[str, str],
        max_bytes: int,
        content: bytes | None = None,
        text: str = "",
    ) -> bytes:
        headers = self._headers
        if content is not None:
            headers = {**headers, "Content-Type": "audio/wav"}
        try:
            async with self._client.stream(
                "POST",
                path,
                params={**params, "mip_opt_out": "true"},
                headers=headers,
                content=content,
                json=None if content is not None else {"text": text},
            ) as response:
                response.raise_for_status()
                media = Message()
                media["Content-Type"] = response.headers.get("content-type", "")
                if content is None:
                    valid_media = (
                        media.get_content_type() == "audio/l16"
                        and media.get_param("rate") == str(TTS_SAMPLE_RATE)
                        and media.get_param("channels", "1") == "1"
                    )
                else:
                    valid_media = media.get_content_type() == "application/json"
                if not valid_media:
                    raise InvalidProviderResponse(
                        "Deepgram returned an unexpected media type"
                    )
                return await read_bounded_response(response, max_bytes)
        except httpx.TimeoutException as exc:
            raise TimeoutError("Deepgram request timed out") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("Deepgram request failed") from exc
