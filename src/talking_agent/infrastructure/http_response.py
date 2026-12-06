import httpx

from talking_agent.application.voice import InvalidProviderResponse


async def read_bounded_response(response: httpx.Response, max_bytes: int) -> bytes:
    if (
        response.headers.get("content-encoding", "identity").strip().lower()
        != "identity"
    ):
        raise InvalidProviderResponse(
            "Provider returned an unexpected content encoding"
        )
    body = bytearray()
    async for chunk in response.aiter_bytes():
        if len(chunk) > max_bytes - len(body):
            raise InvalidProviderResponse("Provider response exceeds the size limit")
        body.extend(chunk)
    return bytes(body)
