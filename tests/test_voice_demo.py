import os
import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def voice_demo():
    script = Path(__file__).resolve().parents[1] / "scripts" / "voice_demo.py"
    spec = spec_from_file_location("voice_demo", script)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("speech", "model", "expected", "absent"),
    [
        (
            "openai",
            "openai",
            (
                "OpenAI распознаёт запись",
                "Текст и контекст диалога отправляются в OpenAI",
                "сгенерирован ИИ",
            ),
            ("звуковой сигнал",),
        ),
        (
            "fake",
            "openai",
            (
                "Тестовый режим. После записи прозвучит звуковой сигнал",
                "Текст и контекст диалога отправляются в OpenAI",
            ),
            ("OpenAI распознаёт запись", "сгенерирован ИИ"),
        ),
        (
            "openai",
            "fake",
            ("OpenAI распознаёт запись", "сгенерирован ИИ"),
            ("Текст и контекст диалога отправляются в OpenAI", "звуковой сигнал"),
        ),
    ],
)
def test_voice_demo_discloses_providers_before_recording_and_rejects_foreign_hosts(
    monkeypatch, voice_demo, speech, model, expected, absent
):
    monkeypatch.setenv("SPEECH_PROVIDER", speech)
    monkeypatch.setenv("LLM_PROVIDER", model)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.chdir(Path(__file__).parent)
    listener = MagicMock()
    listener.__enter__.return_value = listener
    listener.getsockname.return_value = ("127.0.0.1", 8080)
    monkeypatch.setattr(voice_demo, "socket", SimpleNamespace(socket=lambda: listener))
    monkeypatch.setattr(voice_demo.webbrowser, "open", lambda url: None)
    pages = []

    def inspect_server(server, *, sockets):
        assert sockets == [listener]
        with TestClient(server.config.app, base_url="http://127.0.0.1:8080") as client:
            assert (
                client.post(
                    "/v1/conversations", headers={"Host": "foreign.example:8080"}
                ).status_code
                == 400
            )
            page = client.get("/")
            assert page.status_code == 200
            pages.append(page.text)

    monkeypatch.setattr(voice_demo.uvicorn.Server, "run", inspect_server)
    voice_demo.main()

    listener.bind.assert_called_once_with(("127.0.0.1", 0))
    before_recording, _ = pages[0].split('<button id="record"')
    for disclosure in expected:
        assert disclosure in before_recording
    for disclosure in absent:
        assert disclosure not in before_recording


@pytest.mark.parametrize(
    ("args", "provider_environment", "expected"),
    [
        (["voice-talk"], {}, ["openai", "openai"]),
        (
            ["voice-talk", "SPEECH_PROVIDER=deepgram"],
            {"LLM_PROVIDER": "deepseek"},
            ["deepgram", "deepseek"],
        ),
        (
            ["voice-talk-fake", "SPEECH_PROVIDER=deepgram", "LLM_PROVIDER=deepseek"],
            {},
            ["fake", "fake"],
        ),
    ],
)
def test_voice_demo_make_targets_select_providers(
    tmp_path, args, provider_environment, expected
):
    uv = tmp_path / "uv"
    uv.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$SPEECH_PROVIDER" "$LLM_PROVIDER"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)
    environment = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "MAKEFLAGS",
            "MFLAGS",
            "MAKEOVERRIDES",
            "SPEECH_PROVIDER",
            "LLM_PROVIDER",
        }
    }
    environment.update(provider_environment)
    environment["PATH"] = f"{tmp_path}{os.pathsep}{os.environ['PATH']}"
    result = subprocess.run(
        ["make", *args],
        cwd=Path(__file__).parent.parent,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines()[-2:] == expected
