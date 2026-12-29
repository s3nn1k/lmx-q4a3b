# План: LocalMaxxer API для pi

## Задачи

### 1. Сборка форка на Mac - ~/projects/personal/localmax
Зависимости: нет
Исполнитель: main
- сборка `engine/` из исходников на M1 Pro: glslang, MoltenVK, cargo release; проверка `--version` и `probe` - 3 ч
Статус: смержен

### 2. Модель на диске - ~/projects/personal/localmax
Зависимости: нет
Исполнитель: main
- Qwen4 Compact 2-bit (23.4 ГБ) и turbo-драфтер (790 МБ) в `~/Library/Application Support/LocalMaxxer/models/qwen4-35b-a3b/` со сверкой sha256 - 1 ч
Статус: смержен

### 3. `lmx-engine api`: транспорт и базовый стрим - ~/projects/personal/localmax
Зависимости: 1
Исполнитель: worker + reviewer
- подкоманда `api`: CLI, загрузка модели с `--context`, std HTTP/1.1, `/v1/models`, `/v1/chat/completions` SSE (content, finish stop/length, `[DONE]`), ошибки 400/404/405/500, unit-тесты - полдня
Статус: смержен

### 4. `api`: reasoning, redo, usage, отмена - ~/projects/personal/localmax
Зависимости: 3
Исполнитель: worker + reviewer
- `reasoning_content` из `tokens.think`, `redo`-дельта, `usage` из `done.stats`, обрыв клиента -> cancel, unit-тесты - полдня
Статус: смержен

### 5. Tools - ~/projects/personal/localmax
Зависимости: 4
Исполнитель: worker + reviewer
- поле `tools` в `generate` -> шаблон с инструментами; `tool_calls` в SSE и `finish_reason`; маппинг истории OpenAI - полдня
Статус: смержен

### 6. Подключение к pi и замер - ~/projects/personal/localmax
Зависимости: 5
Исполнитель: main
- `models.json` для pi, сессия с инструментами, замер tok/s, prefill, RSS; README - 3 ч
Статус: смержен

### 7. GPU-эксперты для mixed-quant - ~/projects/personal/localmax
Зависимости: 6
Исполнитель: worker + reviewer
- kind gate/up/down на слой, упаковка в push-constant, GU-шейдеры (включая apple), продюсеры DeepSeek, тест - полдня
Статус: смержен

### 8. Удаление DeepSeek - ~/projects/personal/localmax
Зависимости: 7
Исполнитель: worker + reviewer
- удаление deepseek/**, ds_* и мёртвых шейдеров/модулей, чистка build/catalog/runtime/tuner/fetch/gpu/kernels/tokenizer/tools - полдня
Статус: смержен

## Выкатка
1. Запустить `lmx-engine api --model qwen4-35b-a3b --variant ud_iq2_xxs --context 131072 --port 8090` -> `GET /v1/models` отвечает, pi видит модель -> сессия в pi
Откат: остановить процесс, убрать провайдера из `~/.pi/agent/models.json`
