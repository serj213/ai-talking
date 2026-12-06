from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

HEALTH_PATH = "/health"

HEALTH_STATUS_CODE = 200

class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]

class CreateConversationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: str

class SendMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=1000)

class SendMessageResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: str

class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str


VOICE_PATH = '/v1/conversations/{conversation_id}/voice-messages'
VOICE_OPERATION = {'summary': 'Голосовая реплика',
 'operationId': 'send_voice_message',
 'requestBody': {'description': 'WAV PCM16 little-endian, моно, 16 кГц. До 30 секунд и 1 МиБ.',
                 'required': True,
                 'content': {'audio/wav': {'schema': {'type': 'string', 'format': 'binary'}}}}}
VOICE_RESPONSES: dict[int | str, dict[str, Any]] = {'200': {'description': 'Строки NDJSON в UTF-8. Каждая завершается LF. Событие status '
                        'предшествует вызову этапа, llm также охватывает ожидание очереди. '
                        'Последняя строка содержит единственное событие result или error. EOF до '
                        'такого события означает обрыв.',
         'headers': {'Cache-Control': {'required': True,
                                       'schema': {'type': 'string', 'const': 'no-store'}},
                     'X-Accel-Buffering': {'required': True,
                                           'schema': {'type': 'string', 'const': 'no'}}},
         'content': {'application/x-ndjson': {'schema': {'type': 'string',
                                                         'x-ndjson-item-schema': {'$ref': '#/components/schemas/VoiceEvent'}}}}},
 '404': {'description': 'conversation_not_found',
         'content': {'application/json': {'schema': {'$ref': '#/components/schemas/ErrorResponse'}}}},
 '408': {'description': 'upload_timeout',
         'content': {'application/json': {'schema': {'$ref': '#/components/schemas/ErrorResponse'}}}},
 '413': {'description': 'audio_too_large',
         'content': {'application/json': {'schema': {'$ref': '#/components/schemas/ErrorResponse'}}}},
 '415': {'description': 'unsupported_audio_format',
         'content': {'application/json': {'schema': {'$ref': '#/components/schemas/ErrorResponse'}}}},
 '422': {'description': 'invalid_audio или audio_too_long',
         'content': {'application/json': {'schema': {'$ref': '#/components/schemas/ErrorResponse'}}}}}
VOICE_SCHEMAS = {'VoiceEvent': {'oneOf': [{'$ref': '#/components/schemas/VoiceStatusEvent'},
                          {'$ref': '#/components/schemas/VoiceResultEvent'},
                          {'$ref': '#/components/schemas/VoiceErrorEvent'}]},
 'VoiceStatusEvent': {'type': 'object',
                      'properties': {'type': {'const': 'status'},
                                     'stage': {'type': 'string', 'enum': ['stt', 'llm', 'tts']}},
                      'required': ['type', 'stage'],
                      'additionalProperties': False},
 'VoiceResultEvent': {'type': 'object',
                      'properties': {'type': {'const': 'result'},
                                     'media_type': {'const': 'audio/wav'},
                                     'audio_base64': {'type': 'string',
                                                      'contentEncoding': 'base64',
                                                      'contentMediaType': 'audio/wav'},
                                     'emotion': {'type': 'string',
                                                 'enum': ['neutral',
                                                          'happy',
                                                          'thoughtful',
                                                          'surprised',
                                                          'concerned',
                                                          'encouraging']}},
                      'required': ['type', 'media_type', 'audio_base64', 'emotion'],
                      'additionalProperties': False},
 'VoiceErrorEvent': {'type': 'object',
                     'properties': {'type': {'const': 'error'},
                                    'stage': {'type': 'string', 'enum': ['stt', 'llm', 'tts']},
                                    'code': {'type': 'string',
                                             'enum': ['stt_unavailable',
                                                      'stt_timeout',
                                                      'stt_invalid_response',
                                                      'stt_no_speech',
                                                      'stt_transcript_too_long',
                                                      'llm_unavailable',
                                                      'llm_timeout',
                                                      'llm_invalid_response',
                                                      'llm_invalid_reply',
                                                      'tts_unavailable',
                                                      'tts_timeout',
                                                      'tts_invalid_response',
                                                      'voice_deadline_exceeded']}},
                     'required': ['type', 'stage', 'code'],
                     'additionalProperties': False},
 'ErrorResponse': {'properties': {'code': {'type': 'string'}},
                   'additionalProperties': False,
                   'type': 'object',
                   'required': ['code']}}
