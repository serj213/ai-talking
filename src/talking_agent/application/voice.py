import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from html import unescape
from typing import Literal, Protocol

import anyio
from markdown_it import MarkdownIt
from markdown_it.token import Token
from pydantic import BaseModel, ConfigDict, Field, field_validator

VoiceStage = Literal["stt", "llm", "tts"]
VoiceProgress = Callable[[VoiceStage], Awaitable[None]]
MAX_TRANSCRIPT_LENGTH = 1000
VOICE_DEADLINE_ERROR = "voice_deadline_exceeded"

HTML_MARKUP = re.compile(
    r"</?[a-z][a-z0-9:_-]*(?=[\s/>])[^<>]*>|<!--|<!doctype\b|<\?", re.IGNORECASE
)
MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])
PLAIN_BLOCK_TOKENS = frozenset(("paragraph_open", "inline", "paragraph_close"))
PLAIN_INLINE_TOKENS = frozenset(("text", "softbreak", "hardbreak"))


def is_plain_inline(token: Token) -> bool:
    children = token.children or ()
    if any(child.type not in PLAIN_INLINE_TOKENS for child in children):
        return False
    plain_text = "".join(
        child.content if child.type == "text" else "\n" for child in children
    )
    return plain_text == token.content


def is_plain_markdown(text: str) -> bool:
    env: dict[str, object] = {}
    tokens = MARKDOWN.parse(text, env)
    return not env.get("references") and all(
        token.type in PLAIN_BLOCK_TOKENS
        and (token.type != "inline" or is_plain_inline(token))
        for token in tokens
    )


def require_voice_budget(deadline: float) -> None:
    if anyio.current_time() >= deadline:
        raise VoiceTurnError(VOICE_DEADLINE_ERROR)


async def voice_checkpoint(deadline: float) -> None:
    await anyio.lowlevel.checkpoint()
    require_voice_budget(deadline)


class Emotion(StrEnum):
    NEUTRAL = "neutral"
    HAPPY = "happy"
    THOUGHTFUL = "thoughtful"
    SURPRISED = "surprised"
    CONCERNED = "concerned"
    ENCOURAGING = "encouraging"


class VoiceModelReply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=2000)
    emotion: Emotion

    @field_validator("text")
    @classmethod
    def validate_text(cls, text: str) -> str:
        if any(not char.isprintable() and char not in "\n\t" for char in text):
            raise ValueError("Voice reply must contain printable text")
        if HTML_MARKUP.search(unescape(text)) or not is_plain_markdown(text):
            raise ValueError("Voice reply must be plain text")
        return text


@dataclass(frozen=True)
class VoiceReply:
    audio: bytes
    emotion: Emotion


class SpeechProvider(Protocol):
    async def transcribe(self, audio: bytes) -> str: ...

    async def synthesize(self, text: str) -> bytes: ...


class InvalidProviderResponse(RuntimeError):
    pass


class VoiceTurnError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code
