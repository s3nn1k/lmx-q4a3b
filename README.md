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

Без `--variant` движок ищет веса сначала в самом каталоге модели, затем в его
подкаталогах по алфавиту.

## Запуск

```sh
LMX_MODELS="$HOME/Library/Application Support/LocalMaxxer/models" ./engine/target/release/lmx-engine api --model qwen4-35b-a3b --variant ud_iq2_xxs --port 8090
```

- контекст по умолчанию 262144, `--context` меняет его в диапазоне
  2048..1048576;
- KV-кеш по умолчанию q4, `LMX_KV_Q8=1` включает q8, `LMX_KVF16=1` - fp16;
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
    "localmax": {
      "name": "localmax",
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
          "contextWindow": 262144,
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

Затем `pi --provider localmax --model qwen4-35b-a3b`.

## Замеры M1 Pro 16 ГБ, macOS 27, контекст 262144

- GPU-путь экспертов включён для mixed-quant UD-IQ2_XXS (gate/up разных типов):
  5665 слотов кеша, 8.67 ГБ VRAM;
- загрузка модели ~20 с, прогрев экспертов 5–20 с;
- префилл ~70 tok/s на промпте 6.4k токенов;
- декодирование ~33-35 tok/s;
- needle: q8 на 107K - HIT за 1535 с, q4 на 191K - HIT за 3373 с;
- префикс-кеш: запрос с тем же началом - TTFT 1–4 с;
- второй запрос ждёт, пока завершится первый.
