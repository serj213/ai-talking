import json
from pathlib import Path
from pprint import pformat

project_root = Path(__file__).parent.parent
source_path = project_root / "openapi" / "openapi.yaml"
target_path = project_root / "src" / "talking_agent" / "transport" / "http" / "generated_contract.py"


def main() -> None:
    contract = json.loads(source_path.read_text())
    health_path = next(iter(contract["paths"]))
    health_status_code = next(iter(contract["paths"][health_path]["get"]["responses"]))
    status_value = contract["components"]["schemas"]["HealthResponse"]["properties"]["status"]["const"]

    voice_path = next(path for path in contract["paths"] if path.endswith("/voice-messages"))
    voice_operation = dict(contract["paths"][voice_path]["post"])
    voice_operation.pop("parameters")
    voice_responses = voice_operation.pop("responses")
    voice_schemas = {
        name: schema
        for name, schema in contract["components"]["schemas"].items()
        if name.startswith("Voice") or name == "ErrorResponse"
    }

    target_path.write_text(
        "from typing import Any, Literal\n\n"
        "from pydantic import BaseModel, ConfigDict, Field\n\n"
        f'HEALTH_PATH = "{health_path}"\n\n'
        f"HEALTH_STATUS_CODE = {health_status_code}\n\n"
        "class HealthResponse(BaseModel):\n"
        "    model_config = ConfigDict(extra=\"forbid\")\n\n"
        f"    status: Literal[\"{status_value}\"]\n\n"
        "class CreateConversationResponse(BaseModel):\n"
        "    model_config = ConfigDict(extra=\"forbid\")\n\n"
        "    conversation_id: str\n\n"
        "class SendMessageRequest(BaseModel):\n"
        "    model_config = ConfigDict(extra=\"forbid\")\n\n"
        "    text: str = Field(min_length=1, max_length=1000)\n\n"
        "class SendMessageResponse(BaseModel):\n"
        "    model_config = ConfigDict(extra=\"forbid\")\n\n"
        "    reply: str\n\n"
        "class ErrorResponse(BaseModel):\n"
        "    model_config = ConfigDict(extra=\"forbid\")\n\n"
        "    code: str\n\n\n"
        f"VOICE_PATH = {voice_path!r}\n"
        f"VOICE_OPERATION = {pformat(voice_operation, sort_dicts=False, width=99)}\n"
        f"VOICE_RESPONSES: dict[int | str, dict[str, Any]] = {pformat(voice_responses, sort_dicts=False, width=99)}\n"
        f"VOICE_SCHEMAS = {pformat(voice_schemas, sort_dicts=False, width=99)}\n"
    )


if __name__ == "__main__":
    main()
