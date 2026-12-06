# Проверка голосового API через Postman

Откройте три терминала. В первом запустите локальную имитацию речевого сервиса и LLM из корня репозитория.

```sh
postman simulation run postman/simulations/voice-mvp.sim.yaml --port 49172 --no-history
```

Во втором запустите backend с тестовыми ключами и адресами.

```sh
SPEECH_PROVIDER=deepgram DEEPGRAM_API_KEY=local-test \
DEEPGRAM_BASE_URL=http://127.0.0.1:49172/speech \
LLM_PROVIDER=deepseek DEEPSEEK_API_KEY=local-test \
DEEPSEEK_BASE_URL=http://127.0.0.1:49172/speech make run
```

В третьем терминале запустите коллекцию. Для сценария достаточно короткой тестовой записи WAV PCM 16 bit, mono, 16 kHz. Укажите путь к ней относительно текущего каталога. Для локальной имитации используйте WAV с тишиной, поскольку журнал Postman может включать тела запросов.

```sh
python3 - <<'PYTHON'
import wave

with wave.open("voice-input.wav", "wb") as recording:
    recording.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    recording.writeframes(bytes(3200))
PYTHON
```

```sh
postman collection run postman/collections/voice-mvp --no-report-events \
  --env-var wav_file=voice-input.wav
```

Коллекция проверяет создание сессии, порядок стадий, форму результата и отклонение неподдерживаемого формата. Имитация возвращает фиксированные транскрипт, реплику и PCM с тишиной. Чтобы проверить отказ синтеза, перезапустите backend с `DEEPGRAM_BASE_URL=http://127.0.0.1:49172/speech/fail-tts` и добавьте `--env-var expected_terminal=tts_unavailable` к команде прогона коллекции.
