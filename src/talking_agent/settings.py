from math import isfinite
from typing import Literal

from pydantic import (
    AliasChoices,
    Field,
    HttpUrl,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        validate_by_name=True,
        hide_input_in_errors=True,
    )

    environment: Literal["development", "test", "production"] = Field(
        default="development",
        validation_alias="APP_ENV",
    )
    openai_api_key: SecretStr | None = Field(
        default=None,
        validation_alias="OPENAI_API_KEY",
    )
    deepseek_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("DEEPSEEK_API_KEY!", "DEEPSEEK_API_KEY"),
    )
    llm_provider: Literal["fake", "deepseek", "openai"] = Field(
        default="fake",
        validation_alias="LLM_PROVIDER",
    )
    deepseek_model: str = Field(
        default="deepseek-flash",
        validation_alias="DEEPSEEK_MODEL",
    )
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        validation_alias="DEEPSEEK_BASE_URL",
    )
    llm_timeout_seconds: float = Field(
        default=10,
        gt=0,
        validation_alias="LLM_TIMEOUT_SECONDS",
    )
    llm_max_output_tokens: int = Field(
        default=120,
        gt=0,
        validation_alias="LLM_MAX_OUTPUT_TOKENS",
    )
    llm_max_context_messages: int = Field(
        default=20,
        gt=0,
        validation_alias="LLM_MAX_CONTEXT_MESSAGES",
    )

    speech_provider: Literal["fake", "deepgram", "openai"] = Field(
        default="fake",
        validation_alias="SPEECH_PROVIDER",
    )
    deepgram_api_key: SecretStr | None = Field(
        default=None, validation_alias="DEEPGRAM_API_KEY"
    )
    deepgram_base_url: HttpUrl = Field(
        default=HttpUrl("https://api.deepgram.com"),
        validation_alias="DEEPGRAM_BASE_URL",
    )
    voice_timeout_seconds: float = Field(
        default=30,
        gt=0,
        allow_inf_nan=False,
        validation_alias="VOICE_TIMEOUT_SECONDS",
    )

    @field_validator("deepgram_base_url")
    @classmethod
    def validate_deepgram_url(cls, url: HttpUrl) -> HttpUrl:
        if (
            url.username is not None
            or url.password is not None
            or url.query is not None
            or url.fragment is not None
        ):
            raise ValueError(
                "DEEPGRAM_BASE_URL must contain only an origin and optional path"
            )
        return url

    @model_validator(mode="after")
    def validate_providers(self) -> "AppSettings":
        if self.llm_provider == "openai" and not isfinite(self.llm_timeout_seconds):
            raise ValueError(
                "LLM_TIMEOUT_SECONDS must be finite when LLM_PROVIDER is openai"
            )
        if self.speech_provider == "openai" or self.llm_provider == "openai":
            key = self.openai_api_key.get_secret_value() if self.openai_api_key else ""
            if not key or any(not 33 <= ord(char) <= 126 for char in key):
                raise ValueError(
                    "OPENAI_API_KEY must be a non-empty token when using OpenAI"
                )
        if self.llm_provider == "deepseek" and (
            self.deepseek_api_key is None
            or not self.deepseek_api_key.get_secret_value()
        ):
            raise ValueError(
                "DEEPSEEK_API_KEY is required when LLM_PROVIDER is deepseek"
            )
        if self.speech_provider == "deepgram":
            key = (
                self.deepgram_api_key.get_secret_value()
                if self.deepgram_api_key is not None
                else ""
            )
            if not key or any(not 33 <= ord(char) <= 126 for char in key):
                raise ValueError(
                    "DEEPGRAM_API_KEY must be a non-empty token when SPEECH_PROVIDER is deepgram"
                )
        return self
