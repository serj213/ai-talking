import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from pydantic import ValidationError

from talking_agent.application.voice import (
    MAX_TRANSCRIPT_LENGTH,
    Emotion,
    SpeechProvider,
    VoiceModelReply,
    VoiceProgress,
    VoiceReply,
    VoiceTurnError,
    voice_checkpoint,
)

SYSTEM_PROMPT = (
    "You are a friendly conversation partner helping the user practise American English. "
    "Reply in English with one to three short sentences and one natural question."
)

VOICE_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + ' Return a JSON object with exactly "text" and "emotion". '
    + '"text" is the spoken reply as plain text, without markup. '
    + '"emotion" is one of: '
    + ", ".join(Emotion)
    + '. Example: {"text":"That sounds fun! What did you enjoy most?","emotion":"happy"}'
)


@dataclass(frozen=True)
class ConversationMessage:
    role: str
    content: str


@dataclass(frozen=True)
class GenerateReplyRequest:
    messages: tuple[ConversationMessage, ...]
    voice: bool = False


class LanguageModel(Protocol):
    async def generate(self, request: GenerateReplyRequest) -> str: ...


class ConversationStore(Protocol):
    async def create(self, conversation_id: str) -> None: ...

    async def get_messages(
        self, conversation_id: str
    ) -> tuple[ConversationMessage, ...]: ...

    async def append(
        self, conversation_id: str, messages: tuple[ConversationMessage, ...]
    ) -> None: ...


class ConversationService:
    def __init__(
        self,
        store: ConversationStore,
        language_model: LanguageModel,
        max_context_messages: int = 20,
    ) -> None:
        self._store = store
        self._language_model = language_model
        self._max_context_messages = max_context_messages
        self._locks: dict[str, asyncio.Lock] = {}

    async def create(self) -> str:
        conversation_id = str(uuid4())
        await self._store.create(conversation_id)
        self._locks[conversation_id] = asyncio.Lock()
        return conversation_id

    def require_conversation(self, conversation_id: str) -> asyncio.Lock:
        lock = self._locks.get(conversation_id)
        if lock is None:
            raise LookupError("conversation not found")
        return lock

    async def reply(self, conversation_id: str, text: str) -> str:
        async with self.require_conversation(conversation_id):
            reply = await self._generate(conversation_id, text)
            await self._append_turn(conversation_id, text, reply)
            return reply

    async def reply_voice[PreparedReply](
        self,
        conversation_id: str,
        audio: bytes,
        speech: SpeechProvider,
        progress: VoiceProgress,
        prepare: Callable[[VoiceReply], PreparedReply],
        *,
        deadline: float,
    ) -> PreparedReply:
        lock = self.require_conversation(conversation_id)
        await progress("stt")
        await voice_checkpoint(deadline)
        transcript = (await speech.transcribe(audio)).strip()
        if not transcript:
            raise VoiceTurnError("stt_no_speech")
        if len(transcript) > MAX_TRANSCRIPT_LENGTH:
            raise VoiceTurnError("stt_transcript_too_long")

        await progress("llm")
        async with lock:
            response = await self._generate(
                conversation_id, transcript, deadline=deadline
            )
            try:
                reply = VoiceModelReply.model_validate_json(response)
            except ValidationError as exc:
                raise VoiceTurnError("llm_invalid_reply") from exc
            await progress("tts")
            await voice_checkpoint(deadline)
            audio_reply = await speech.synthesize(reply.text)
            prepared = prepare(VoiceReply(audio=audio_reply, emotion=reply.emotion))
            await voice_checkpoint(deadline)
            await self._append_turn(conversation_id, transcript, reply.text)
        return prepared

    async def _generate(
        self, conversation_id: str, text: str, *, deadline: float | None = None
    ) -> str:
        messages = await self._store.get_messages(conversation_id)
        voice = deadline is not None
        prompt = VOICE_SYSTEM_PROMPT if voice else SYSTEM_PROMPT
        request = GenerateReplyRequest(
            messages=(ConversationMessage(role="system", content=prompt),)
            + messages[-self._max_context_messages :]
            + (ConversationMessage(role="user", content=text),),
            voice=voice,
        )
        if deadline is not None:
            await voice_checkpoint(deadline)
        return await self._language_model.generate(request)

    async def _append_turn(self, conversation_id: str, text: str, reply: str) -> None:
        await self._store.append(
            conversation_id,
            (
                ConversationMessage(role="user", content=text),
                ConversationMessage(role="assistant", content=reply),
            ),
        )
