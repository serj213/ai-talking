from math import sin, tau
from struct import pack

from talking_agent.infrastructure.wav_audio import encode_wav


def _make_test_tone() -> bytes:
    sample_rate = 24000
    tone_frequency = 500
    duration_ms = 1500
    samples_per_cycle = sample_rate // tone_frequency
    cycle = b"".join(
        pack("<h", round(5000 * sin(tau * sample / samples_per_cycle)))
        for sample in range(samples_per_cycle)
    )
    return encode_wav(cycle * (tone_frequency * duration_ms // 1000), sample_rate)


_TEST_TONE = _make_test_tone()


class FakeSpeechProvider:
    async def transcribe(self, audio: bytes) -> str:
        return "Hello from the fake speech provider."

    async def synthesize(self, text: str) -> bytes:
        return _TEST_TONE
