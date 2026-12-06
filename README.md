# Talking Agent backend

Backend голосового агента для практики разговорного английского.

## Требования

- Python 3.13
- uv

## Установка

```text
uv sync --locked --all-groups
cp .env.example .env
```

API-ключи задаются в локальном `.env`. Этот файл не добавляется в Git.

## Проверки

```text
uv run pytest
uv run ruff check .
uv run mypy src
make gen-openapi
make check
```

## Запуск

```text
uv run talking-agent
```

## Голосовой диалог

Для голосового разговора на английском задайте `OPENAI_API_KEY` в `.env` или в окружении и запустите из каталога проекта.

```text
make voice-talk
```

Команда откроет локальную страницу в браузере. Нажмите «Начать запись», разрешите доступ к микрофону и после фразы нажмите «Отправить реплику». OpenAI распознаёт запись, формирует ответ с учётом предыдущих реплик на этой странице и озвучивает его сгенерированным голосом. Если браузер блокирует автовоспроизведение, нажмите ▶ в плеере. Остановить сервер можно через `Ctrl+C`.

Команда `make voice-talk-fake` запускает демо без внешних запросов. После реплики плеер воспроизводит тестовый звуковой сигнал длительностью 1,5 секунды.

Для работы с Deepgram и DeepSeek задайте `DEEPGRAM_API_KEY` и `DEEPSEEK_API_KEY` в `.env` и укажите провайдеров в параметрах команды.

```text
make voice-talk SPEECH_PROVIDER=deepgram LLM_PROVIDER=deepseek
```

Готовую запись на macOS можно отправить командой `make voice-check AUDIO=phrase.m4a`. Команда поднимет временный backend, покажет события и сохранит `reply.wav`. Путь ответа можно задать через `REPLY`.

Создайте диалог одним запросом `POST /v1/conversations`. Затем отправляйте одну законченную реплику в `POST /v1/conversations/{conversation_id}/voice-messages`. Тело запроса — WAV PCM16 little-endian, моно, 16 кГц, до 30 секунд и 1 МиБ. Передавайте байты файла с заголовком `Content-Type: audio/wav`.

В примере Python читает NDJSON по мере поступления и сохраняет аудио ответа в `reply.wav`. Подготовьте входной файл `utterance.wav` в нужном формате.

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

base_url = "http://localhost:8000/v1/conversations"

with urlopen(Request(base_url, method="POST")) as response:
    conversation_id = json.load(response)["conversation_id"]

request = Request(
    f"{base_url}/{conversation_id}/voice-messages",
    data=Path("utterance.wav").read_bytes(),
    headers={"Content-Type": "audio/wav"},
)
with urlopen(request, timeout=35) as response:
    for line in response:
        event = json.loads(line)
        if event["type"] == "status":
            print(event["stage"], flush=True)
        elif event["type"] == "result":
            Path("reply.wav").write_bytes(base64.b64decode(event["audio_base64"], validate=True))
            print(event["emotion"])
            break
        elif event["type"] == "error":
            raise RuntimeError(f'{event["stage"]}: {event["code"]}')
    else:
        raise RuntimeError("Voice stream ended before the terminal event")
```

После успешной проверки загрузки сервер открывает поток `application/x-ndjson`. События `status` показывают распознавание (`stt`), ожидание очереди и ответ модели (`llm`), затем синтез (`tts`). Прочитайте поток до одного завершающего события `result` или `error`. При ошибке до открытия потока сервер отвечает HTTP 4xx с JSON `{"code":"..."}`. Все коды и структура событий описаны в [OpenAPI](openapi/openapi.yaml).

Голосовые и текстовые реплики используют одну историю диалога. Голосовая пара записывается после синтеза. После записи ответ всё ещё может потеряться при обрыве соединения. Аудио обрабатывается в памяти.

При синтезе через OpenAI сервер сверяет текст ответа со стенограммой озвучки. Допустимы канонически эквивалентные символы Unicode (NFC), обычный и типографский апостроф, типографский дефис с переносом или без переноса, а также различия в количестве пробелов и табуляций внутри строки и по её краям. Регистр, знаки, переносы строк и форма записи чисел должны совпадать. При расхождении клиент получает `tts_invalid_response` до выдачи аудио и записи реплики в историю.

### Настройки провайдеров

- `SPEECH_PROVIDER=fake` по умолчанию. Распознавание возвращает фиксированную фразу, синтез — WAV с тестовым звуковым сигналом. `LLM_PROVIDER=fake` возвращает предсказуемый ответ с эмоцией `neutral`.
- `SPEECH_PROVIDER=openai` включает распознавание GPT Transcribe и синтез GPT Audio 1.5. `LLM_PROVIDER=openai` включает ответы GPT-5.4 mini. Для любого из этих режимов нужен `OPENAI_API_KEY`. `make voice-talk` выбирает оба провайдера OpenAI, если их не указать в параметрах команды или в окружении.
- `SPEECH_PROVIDER=deepgram` включает распознавание Nova-3 и синтез Aura-2. Укажите `DEEPGRAM_API_KEY` в локальном окружении. `DEEPGRAM_BASE_URL` по умолчанию равен `https://api.deepgram.com`. Запросы к Deepgram используют `mip_opt_out=true`. [Политика обработки данных Deepgram](https://developers.deepgram.com/trust-security/your-data)
- `LLM_PROVIDER=deepseek` и `DEEPSEEK_API_KEY` включают ответы DeepSeek. Остальные настройки модели перечислены в [.env.example](.env.example).
- `VOICE_TIMEOUT_SECONDS` задаёт общий срок от начала загрузки до подготовки ответа и записи реплик, включая очередь диалога. По умолчанию 30 секунд. В открытом потоке на одну попытку отправки завершающего события сервер отводит оставшееся до срока время или 250 мс, если остаток меньше. Сетевые операции распознавания и синтеза ограничены 10 секундами или меньшим общим лимитом.
