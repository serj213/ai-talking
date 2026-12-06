import json

import httpx

from talking_agent.application.conversations import GenerateReplyRequest
from talking_agent.application.voice import InvalidProviderResponse
from talking_agent.infrastructure.http_response import read_bounded_response

MAX_VOICE_LLM_RESPONSE_BYTES = 128 * 1024


class DeepSeekLanguageModel:
    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        model: str,
        max_output_tokens: int = 120,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._model = model
        self._max_output_tokens = max_output_tokens

    async def generate(self, request: GenerateReplyRequest) -> str:
        payload: dict[str, object] = {
            "model": self._model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "max_tokens": self._max_output_tokens,
            "thinking": {"type": "disabled"},
            "stream": False,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if request.voice:
            payload["response_format"] = {"type": "json_object"}
            headers["Accept-Encoding"] = "identity"
        try:
            async with self._client.stream(
                "POST", "/chat/completions", headers=headers, json=payload
            ) as response:
                response.raise_for_status()
                if request.voice:
                    data = await read_bounded_response(response, MAX_VOICE_LLM_RESPONSE_BYTES)
                else:
                    data = await response.aread()
            content = json.loads(data)["choices"][0]["message"]["content"]
        except httpx.TimeoutException as exc:
            raise TimeoutError("DeepSeek request timed out") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError("DeepSeek request failed") from exc
        except (LookupError, TypeError, ValueError, RecursionError) as exc:
            raise InvalidProviderResponse("DeepSeek returned an invalid response") from exc
        if not isinstance(content, str) or not content.strip():
            raise InvalidProviderResponse("DeepSeek returned an empty response")
        return content.strip()
