import json
from pathlib import Path

from fastapi.routing import APIRoute

from talking_agent.main import create_app
from talking_agent.settings import AppSettings
from talking_agent.transport.http.generated_contract import HEALTH_STATUS_CODE
from talking_agent.transport.http.health import router as health_router


def test_runtime_openapi_matches_source_contract() -> None:
    source = json.loads((Path(__file__).parent.parent / "openapi/openapi.yaml").read_text())
    runtime = create_app(AppSettings(_env_file=None)).openapi()

    assert runtime["paths"]["/health"] == source["paths"]["/health"]
    assert runtime["components"]["schemas"]["HealthResponse"] == source["components"]["schemas"]["HealthResponse"]
    assert "/v1/conversations" in source["paths"]
    assert "/v1/conversations/{conversation_id}/messages" in source["paths"]
    assert HEALTH_STATUS_CODE == 200


def test_health_route_uses_generated_status_code() -> None:
    route = next(
        route
        for route in health_router.routes
        if isinstance(route, APIRoute) and route.path == "/health"
    )

    assert route.status_code == HEALTH_STATUS_CODE


def test_voice_openapi_stream_matches_source_and_declares_per_line_events() -> None:
    source = json.loads((Path(__file__).parent.parent / "openapi/openapi.yaml").read_text())
    runtime = create_app(AppSettings(_env_file=None)).openapi()
    path = "/v1/conversations/{conversation_id}/voice-messages"

    operation = runtime["paths"][path]["post"]
    assert operation == source["paths"][path]["post"]
    assert operation["requestBody"]["content"]["audio/wav"]["schema"]["format"] == "binary"
    stream = operation["responses"]["200"]["content"]["application/x-ndjson"]
    assert stream["schema"] == {
        "type": "string", "x-ndjson-item-schema": {"$ref": "#/components/schemas/VoiceEvent"}
    }
    for name in ("VoiceEvent", "VoiceStatusEvent", "VoiceResultEvent", "VoiceErrorEvent", "ErrorResponse"):
        assert runtime["components"]["schemas"][name] == source["components"]["schemas"][name]
