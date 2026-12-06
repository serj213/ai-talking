import struct

from fastapi import Request

MAX_AUDIO_BYTES = 1024 * 1024
SAMPLE_RATE = 16000
MAX_FRAMES = 30 * SAMPLE_RATE
PCM_FORMAT = (1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16)
PCM_SUBFORMAT = bytes.fromhex("0100000000001000800000aa00389b71")


class AudioUploadError(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


async def read_wav(request: Request) -> bytes:
    media_type = (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
    )
    if media_type != "audio/wav":
        raise AudioUploadError(415, "unsupported_audio_format")

    audio = bytearray()
    async for chunk in request.stream():
        if len(chunk) > MAX_AUDIO_BYTES - len(audio):
            raise AudioUploadError(413, "audio_too_large")
        audio.extend(chunk)
    validate_wav(audio)
    return bytes(audio)


def validate_wav(audio: bytearray) -> None:
    if (
        len(audio) < 12
        or audio[:4] != b"RIFF"
        or audio[8:12] != b"WAVE"
        or struct.unpack_from("<I", audio, 4)[0] != len(audio) - 8
    ):
        raise AudioUploadError(422, "invalid_audio")

    format_seen = False
    data_size = 0
    offset = 12
    while offset < len(audio):
        if len(audio) - offset < 8:
            raise AudioUploadError(422, "invalid_audio")
        name, size = struct.unpack_from("<4sI", audio, offset)
        start = offset + 8
        end = start + size
        offset = end + (size % 2)
        if offset > len(audio):
            raise AudioUploadError(422, "invalid_audio")
        if name == b"fmt ":
            if format_seen or not is_pcm_format(audio, start, size):
                raise AudioUploadError(422, "invalid_audio")
            format_seen = True
        elif name == b"data":
            if not format_seen or data_size or size == 0 or size % 2:
                raise AudioUploadError(422, "invalid_audio")
            data_size = size

    if not data_size:
        raise AudioUploadError(422, "invalid_audio")
    if data_size // 2 > MAX_FRAMES:
        raise AudioUploadError(422, "audio_too_long")


def is_pcm_format(audio: bytearray, start: int, size: int) -> bool:
    if size < 16:
        return False
    encoding, *parameters = struct.unpack_from("<HHIIHH", audio, start)
    if tuple(parameters) != PCM_FORMAT:
        return False
    if encoding == 1:
        return size == 16 or (
            size == 18 and audio[start + 16 : start + 18] == b"\x00\x00"
        )
    if encoding == 65534 and size >= 40:
        extension_size, valid_bits = struct.unpack_from("<HH", audio, start + 16)
        return (
            extension_size == size - 18
            and valid_bits == 16
            and audio[start + 24 : start + 40] == PCM_SUBFORMAT
        )
    return False
