.PHONY: check gen-openapi run voice-check voice-talk voice-talk-fake

AUDIO ?=
REPLY ?= reply.wav
VOICE_BASE_URL ?=
export AUDIO REPLY VOICE_BASE_URL

run:
	uv run talking-agent

voice-talk:
	SPEECH_PROVIDER="$${SPEECH_PROVIDER:-openai}" LLM_PROVIDER="$${LLM_PROVIDER:-openai}" uv run --locked python scripts/voice_demo.py

voice-talk-fake:
	SPEECH_PROVIDER=fake LLM_PROVIDER=fake uv run --locked python scripts/voice_demo.py

voice-check: SHELL := /bin/bash
voice-check:
	@set -euo pipefail; \
	if [[ -z "$$AUDIO" || ! -f "$$AUDIO" ]]; then \
		printf 'Set AUDIO to an existing recording, for example make voice-check AUDIO=phrase.m4a\n' >&2; \
		exit 2; \
	fi; \
	if [[ "$$AUDIO" -ef "$$REPLY" || -d "$$REPLY" ]]; then \
		printf 'Set REPLY to a file path separate from the original recording\n' >&2; \
		exit 2; \
	fi; \
	voice_dir=$$(mktemp -d /tmp/talking-agent-voice.XXXXXX); \
	server_pid=; \
	cleanup() { \
		if [[ -n "$$server_pid" ]]; then \
			kill "$$server_pid" 2>/dev/null || true; \
			wait "$$server_pid" 2>/dev/null || true; \
		fi; \
		rm -rf "$$voice_dir"; \
	}; \
	trap cleanup EXIT; \
	trap 'exit 130' INT; \
	trap 'exit 143' TERM; \
	afconvert -f WAVE -d LEI16@16000 -c 1 --mix "$$AUDIO" "$$voice_dir/input.wav"; \
	base_url="$${VOICE_BASE_URL%/}"; \
	curl_options=(-sS); \
	if [[ -z "$$base_url" ]]; then \
		base_url=http://localhost; \
		curl_options+=(--unix-socket "$$voice_dir/backend.sock"); \
		SPEECH_PROVIDER="$${SPEECH_PROVIDER:-fake}" LLM_PROVIDER="$${LLM_PROVIDER:-fake}" \
			uv run --locked uvicorn talking_agent.main:create_app --factory \
			--uds "$$voice_dir/backend.sock" > "$$voice_dir/backend.log" 2>&1 & \
		server_pid=$$!; \
		for ((attempt = 0; attempt < 300; attempt++)); do \
			if curl "$${curl_options[@]}" -f "$$base_url/health" >/dev/null 2>&1; then break; fi; \
			if ! kill -0 "$$server_pid" 2>/dev/null; then break; fi; \
			sleep 0.1; \
		done; \
		if ! curl "$${curl_options[@]}" -f "$$base_url/health" >/dev/null; then \
			cat "$$voice_dir/backend.log" >&2; \
			exit 1; \
		fi; \
	fi; \
	api="$$base_url/v1/conversations"; \
	conversation_id=$$(curl "$${curl_options[@]}" -f -X POST "$$api" | jq -er '.conversation_id'); \
	curl "$${curl_options[@]}" -N --fail-with-body "$$api/$$conversation_id/voice-messages" \
		-H 'Content-Type: audio/wav' --data-binary "@$$voice_dir/input.wav" \
		| tee "$$voice_dir/events.ndjson" | jq --unbuffered 'del(.audio_base64)'; \
	jq -er 'select(.type == "result") | .audio_base64' "$$voice_dir/events.ndjson" \
		| base64 -D > "$$voice_dir/reply.wav"; \
	mv -f -- "$$voice_dir/reply.wav" "$$REPLY"; \
	printf 'Аудио ответа сохранено в %s\n' "$$REPLY"

gen-openapi:
	uv run python scripts/generate_openapi_contract.py

check: gen-openapi
	uv run pytest
	uv run ruff check .
	uv run mypy src
