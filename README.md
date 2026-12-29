# localmax

Форк движка LocalMaxxer: подкоманда `api` даёт OpenAI-совместимый SSE-сервер с
инструментами для pi. Модель - Qwen 4 35B-A3B.

## Сборка

Нужны Rust и glslang, на macOS ещё MoltenVK.

```sh
brew install glslang molten-vk
cd engine
LMX_GLSLANG=/opt/homebrew/bin/glslang MACOSX_DEPLOYMENT_TARGET=13.0 cargo build --release
```

Тесты:
`LMX_GLSLANG=/opt/homebrew/bin/glslang MACOSX_DEPLOYMENT_TARGET=13.0 cargo test --release`.

## Модель

Файлы лежат в `<models>/qwen4-35b-a3b/`:

- `unsloth-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf` и
  `...-00002-of-00002.gguf` - веса Qwen 4 35B-A3B, квант UD-IQ2_XXS;
- `turbo/config.json` и `turbo/model.safetensors` - драфтер DFlash2, 790 МБ.

## Запуск

```sh
LMX_MODELS="$HOME/Library/Application Support/LocalMaxxer/models" ./engine/target/release/lmx-engine api --model qwen4-35b-a3b --variant ud_iq2_xxs --context 131072 --port 8090
```

- готовность -> JSON-строка `{"event":"ready",...}` в stdout, дальше сервер
  слушает порт и выполняет один запрос за раз;
- `GET /v1/models` -> список моделей;
- `POST /v1/chat/completions` только с `stream:true` -> SSE-чанки OpenAI:
  content, reasoning_content, tool_calls, usage, `[DONE]`.

## Подключение pi

Файл `~/.pi/agent/models.json`:

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "localmaxxer": {
      "name": "LocalMaxxer (local)",
      "baseUrl": "http://127.0.0.1:8090/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen 4 35B-A3B (local)",
          "reasoning": true,
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 131072,
          "maxTokens": 8192,
          "thinkingLevelMap": {
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh"
          }
        }
      ]
    }
  }
}
```

Затем `pi --provider localmaxxer --model qwen4-35b-a3b`.

## Замеры M1 Pro 16 ГБ, macOS 27, контекст 131072

- GPU-путь экспертов включён для mixed-quant UD-IQ2_XXS (gate/up разных типов):
  5665 слотов кеша, 8.67 ГБ VRAM;
- загрузка модели ~20 с, прогрев экспертов 5–20 с;
- префилл ~68–73 tok/s: промпт 6.4k токенов читается ~90 с (до патча было ~33
  tok/s и ~200 с);
- декодирование ~27–35 tok/s;
- префикс-кеш: запрос с тем же началом - TTFT 1–4 с;
- второй запрос ждёт, пока завершится первый.
