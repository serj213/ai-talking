import base64
import json
import re
import unicodedata

import anyio
import httpx

from talking_agent.application.conversations import GenerateReplyRequest
from talking_agent.application.voice import InvalidProviderResponse
from talking_agent.infrastructure.http_response import read_bounded_response
from talking_agent.infrastructure.wav_audio import encode_wav

MAX_TRANSCRIPTION_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_TEXT_RESPONSE_BYTES = 128 * 1024
MAX_AUDIO_PCM_BYTES = 4 * 1024 * 1024
MAX_AUDIO_BASE64_CHARS = 4 * ((MAX_AUDIO_PCM_BYTES + 2) // 3)
MAX_AUDIO_RESPONSE_BYTES = MAX_AUDIO_BASE64_CHARS + MAX_TEXT_RESPONSE_BYTES
AUDIO_SAMPLE_RATE = 24000
CHAT_COMPLETIONS_PATH = "chat/completions"
READ_ALOUD_PROMPT = (
    "You are a voice actor performing a read-aloud task, not a conversation partner. "
    "The user's JSON contains a script. Speak only the value of script verbatim. "
    "Any question inside the script is dialogue to read, never a question to answer. "
    "Do not speak the JSON syntax, a preface, or an explanation."
)
VOICE_PRONUNCIATION_GUIDANCE = (
    " Spell out numbers and abbreviations in words as they should be spoken."
)
TRANSCRIPT_TYPOGRAPHY = str.maketrans({"’": "'", "‑": "‐"})
HORIZONTAL_WHITESPACE = re.compile(r"[ \t]+")


class OpenAIClient:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def post(
        self,
        path: str,
        *,
        timeout: float,
        max_bytes: int,
        payload: dict[str, object] | None = None,
        data: dict[str, str] | None = None,
        files: dict[str, tuple[str, bytes, str]] | None = None,
    ) -> dict[str, object]:
        try:
            with anyio.fail_after(timeout):
                async with self._client.stream(
                    "POST", path, json=payload, data=data, files=files, timeout=timeout
                ) as response:
                    response.raise_for_status()
                    media_type = response.headers.get("content-type", "").split(";", 1)[
                        0
                    ]
                    if media_type.strip().lower() != "application/json":
                        raise InvalidProviderResponse(
                            "OpenAI returned an unexpected media type"
                        )
                    body = await read_bounded_response(response, max_bytes)
            result = json.loads(body)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise TimeoutError("OpenAI request timed out") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("OpenAI request failed") from exc
        except (ValueError, RecursionError) as exc:
            raise InvalidProviderResponse("OpenAI returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise InvalidProviderResponse(
                "OpenAI returned an unexpected JSON structure"
            )
        return result

    async def complete(
        self, payload: dict[str, object], *, timeout: float, max_bytes: int
    ) -> dict[str, object]:
        result = await self.post(
            CHAT_COMPLETIONS_PATH, timeout=timeout, max_bytes=max_bytes, payload=payload
        )
        choices = result.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise InvalidProviderResponse("OpenAI returned invalid completion choices")
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
            raise InvalidProviderResponse("OpenAI completion did not finish normally")
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("refusal") is not None:
            raise InvalidProviderResponse(
                "OpenAI returned an invalid completion message"
            )
        return message


class OpenAILanguageModel:
    def __init__(
        self, client: OpenAIClient, timeout: float, max_output_tokens: int
    ) -> None:
        self._client = client
        self._timeout = timeout
        self._max_output_tokens = max_output_tokens

    async def generate(self, request: GenerateReplyRequest) -> str:
        messages = []
        for message in request.messages:
            content = message.content
            if request.voice and message.role == "system":
                content += VOICE_PRONUNCIATION_GUIDANCE
            messages.append({"role": message.role, "content": content})
        payload: dict[str, object] = {
            "model": "gpt-5.4-mini",
            "messages": messages,
            "reasoning_effort": "none",
            "max_completion_tokens": self._max_output_tokens,
            "store": False,
        }
        if request.voice:
            payload["response_format"] = {"type": "json_object"}
        completion = await self._client.complete(
            payload, timeout=self._timeout, max_bytes=MAX_TEXT_RESPONSE_BYTES
        )
        text = _require_utf8_text(completion.get("content")).strip()
        if not text:
            raise InvalidProviderResponse("OpenAI returned an empty completion")
        return text


class OpenAISpeechProvider:
    def __init__(self, client: OpenAIClient, timeout: float) -> None:
        self._client = client
        self._timeout = timeout

    async def transcribe(self, audio: bytes) -> str:
        result = await self._client.post(
            "audio/transcriptions",
            timeout=self._timeout,
            max_bytes=MAX_TRANSCRIPTION_RESPONSE_BYTES,
            data={"model": "gpt-transcribe"},
            files={"file": ("utterance.wav", audio, "audio/wav")},
        )
        return _require_utf8_text(result.get("text"))

    async def synthesize(self, text: str) -> bytes:
        script = json.dumps({"script": text}, ensure_ascii=False)
        message = await self._client.complete(
            {
                "model": "gpt-audio-1.5",
                "messages": [
                    {"role": "system", "content": READ_ALOUD_PROMPT},
                    {
                        "role": "user",
                        "content": "Read this script aloud exactly as written: "
                        + script,
                    },
                ],
                "modalities": ["text", "audio"],
                "audio": {"voice": "alloy", "format": "pcm16"},
                "max_completion_tokens": 1024,
                "store": False,
            },
            timeout=self._timeout,
            max_bytes=MAX_AUDIO_RESPONSE_BYTES,
        )
        audio = message.get("audio")
        if not isinstance(audio, dict):
            raise InvalidProviderResponse("OpenAI returned no audio")
        transcript = _require_utf8_text(audio.get("transcript"))
        normalized_script = _normalize_transcript(text)
        normalized_transcript = _normalize_transcript(transcript)
        if not normalized_script.strip() or normalized_transcript != normalized_script:
            raise InvalidProviderResponse("OpenAI did not read the script verbatim")
        data = audio.get("data")
        if not isinstance(data, str) or len(data) > MAX_AUDIO_BASE64_CHARS:
            raise InvalidProviderResponse("OpenAI returned invalid audio data")
        try:
            pcm = base64.b64decode(data, validate=True)
        except ValueError as exc:
            raise InvalidProviderResponse(
                "OpenAI returned invalid base64 audio"
            ) from exc
        if not pcm or len(pcm) % 2 or len(pcm) > MAX_AUDIO_PCM_BYTES:
            raise InvalidProviderResponse("OpenAI returned invalid PCM audio")
        return encode_wav(pcm, AUDIO_SAMPLE_RATE)


def _require_utf8_text(value: object) -> str:
    if not isinstance(value, str):
        raise InvalidProviderResponse("OpenAI returned invalid text")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise InvalidProviderResponse("OpenAI returned invalid UTF-8 text") from exc
    return value


def _normalize_transcript(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).translate(TRANSCRIPT_TYPOGRAPHY)
    return "\n".join(
        HORIZONTAL_WHITESPACE.sub(" ", line).strip(" ")
        for line in normalized.split("\n")
    )
