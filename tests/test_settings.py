from pathlib import Path

import pytest
from pydantic import ValidationError

from talking_agent.settings import AppSettings


def test_settings_reads_declared_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")

    settings = AppSettings(_env_file=None)

    assert settings.environment == "test"


def test_settings_rejects_unknown_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "unknown")

    with pytest.raises(ValidationError):
        AppSettings(_env_file=None)


def test_settings_define_deepseek_timeout_and_output_limit() -> None:
    settings = AppSettings(_env_file=None)

    assert settings.llm_timeout_seconds == 10
    assert settings.llm_max_output_tokens == 120
    assert settings.llm_max_context_messages == 20


def test_settings_reads_api_keys_from_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "APP_ENV=test\n"
        "OPENAI_API_KEY=openai-test-key\n"
        "DEEPSEEK_API_KEY=deepseek-test-key\n"
    )
    monkeypatch.chdir(tmp_path)

    settings = AppSettings()

    assert settings.environment == "test"
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "openai-test-key"
    assert settings.deepseek_api_key is not None
    assert settings.deepseek_api_key.get_secret_value() == "deepseek-test-key"


def test_settings_reads_deepseek_key_from_local_dotenv_alias(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("DEEPSEEK_API_KEY!=deepseek-test-key\n")
    monkeypatch.chdir(tmp_path)

    settings = AppSettings()

    assert settings.deepseek_api_key is not None
    assert settings.deepseek_api_key.get_secret_value() == "deepseek-test-key"


def test_settings_use_fake_language_model_by_default() -> None:
    settings = AppSettings(_env_file=None)

    assert settings.llm_provider == "fake"


def test_settings_require_deepseek_key_for_deepseek_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(ValidationError, match="DEEPSEEK_API_KEY is required"):
        AppSettings(_env_file=None)


def test_readme_documents_available_commands() -> None:
    readme = (Path(__file__).parent.parent / "README.md").read_text()

    assert "uv run talking-agent" in readme
    assert "make gen-openapi" in readme
    assert "make check" in readme


def test_settings_use_fake_speech_by_default() -> None:
    settings = AppSettings(_env_file=None)
    assert settings.speech_provider == "fake"
    assert settings.voice_timeout_seconds == 30


@pytest.mark.parametrize("key", ["", "  ", "bad\nkey"])
def test_settings_require_valid_deepgram_token(monkeypatch, key) -> None:
    monkeypatch.setenv("SPEECH_PROVIDER", "deepgram")
    monkeypatch.setenv("DEEPGRAM_API_KEY", key)

    with pytest.raises(ValidationError, match="DEEPGRAM_API_KEY") as raised:
        AppSettings(_env_file=None)
    assert "input_value" not in str(raised.value)


@pytest.mark.parametrize("url", ["file:///private/tmp/socket", "https://user:password@example.com", "https://example.com/?q=x"])
def test_settings_reject_invalid_deepgram_base_url(monkeypatch, url) -> None:
    monkeypatch.setenv("DEEPGRAM_BASE_URL", url)

    with pytest.raises(ValidationError, match="DEEPGRAM_BASE_URL"):
        AppSettings(_env_file=None)


@pytest.mark.parametrize("seconds", ["0", "nan", "inf"])
def test_settings_reject_invalid_voice_timeout(monkeypatch, seconds) -> None:
    monkeypatch.setenv("VOICE_TIMEOUT_SECONDS", seconds)

    with pytest.raises(ValidationError, match="VOICE_TIMEOUT_SECONDS"):
        AppSettings(_env_file=None)


@pytest.mark.parametrize("provider_setting", ["SPEECH_PROVIDER", "LLM_PROVIDER"])
@pytest.mark.parametrize("key", [None, "", "  ", "not-a\nsecret", "non-ascii-ñ"])
def test_settings_require_valid_openai_token(monkeypatch, provider_setting, key) -> None:
    monkeypatch.setenv(provider_setting, "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", key)

    with pytest.raises(ValidationError, match="OPENAI_API_KEY") as raised:
        AppSettings(_env_file=None)
    assert "input_value" not in str(raised.value)


def test_settings_reject_infinite_openai_llm_timeout() -> None:
    with pytest.raises(ValidationError, match="LLM_TIMEOUT_SECONDS"):
        AppSettings(
            _env_file=None,
            LLM_PROVIDER="openai",
            OPENAI_API_KEY="test-key",
            LLM_TIMEOUT_SECONDS="inf",
        )


@pytest.mark.parametrize("llm_provider", ["fake", "deepseek"])
def test_settings_preserve_other_llm_timeout_values(llm_provider: str) -> None:
    settings = AppSettings(
        _env_file=None,
        SPEECH_PROVIDER="openai",
        LLM_PROVIDER=llm_provider,
        OPENAI_API_KEY="test-key",
        DEEPSEEK_API_KEY="test-key",
        LLM_TIMEOUT_SECONDS="inf",
    )
    assert settings.llm_timeout_seconds == float("inf")
