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
Статус: в работе

### 3. `lmx-engine api` без tools - ~/projects/personal/localmax
Зависимости: 1
Исполнитель: worker + reviewer
- подкоманда `api`: HTTP/1.1 на 127.0.0.1, `/v1/models`, `/v1/chat/completions` SSE (content, reasoning_content, usage), отмена, `--context` при загрузке модели - полдня
Статус: в работе

### 4. Tools - ~/projects/personal/localmax
Зависимости: 3
Исполнитель: worker + reviewer
- поле `tools` в `generate` -> шаблон с инструментами; `tool_calls` в SSE и `finish_reason`; маппинг истории OpenAI - полдня
Статус: todo

### 5. Подключение к pi и замер - ~/projects/personal/localmax
Зависимости: 4
Исполнитель: main
- `models.json` для pi, сессия с инструментами, замер tok/s, prefill, RSS; README - 3 ч
Статус: todo

## Выкатка
1. Запустить `lmx-engine api --model qwen4-35b-a3b --variant ud_iq2_xxs --context 131072 --port 8090` -> `GET /v1/models` отвечает, pi видит модель -> сессия в pi
Откат: остановить процесс, убрать провайдера из `~/.pi/agent/models.json`
