# lmx-q4a3b

Локальный OpenAI-совместимый SSE-сервер для pi: форк движка LocalMaxxer, одна
модель Qwen 4 35B-A3B (UD-IQ2_XXS + драфтер DFlash2), Apple Silicon/macOS
(Vulkan через MoltenVK), контекст 262144, KV q4, один запрос за раз, только
`stream: true`.

## Сборка

Нужны Rust с cargo и glslang; на macOS molten-vk ставится через brew.

```sh
brew install glslang molten-vk
make build
make test
```

`make build` собирает release-бинарь и копирует его в `bin/lmx`; `make test`
запускает тесты. Если `glslang` не в `PATH`, путь задаётся `LMX_GLSLANG`.

## Модель

Модель лежит в `.models/qwen4-35b-a3b/`. Нужны файлы:

- `unsloth-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
- `unsloth-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf`
- `turbo/config.json`
- `turbo/model.safetensors`

Подкаталог варианта выбирается первым, если его имя (без учёта регистра, `_` как
`-`) равно `ud_iq2_xxs` или оканчивается на `-ud_iq2_xxs`; иначе веса ищутся в
корне модели и остальных подкаталогах по алфавиту. Сервер ищет `.models` в
текущем каталоге, затем рядом с бинарём (`../.models` для `bin/lmx`,
`../../.models` для `target/release/lmx`); запуск из корня репозитория берёт
корневой `.models`.

## Запуск

```sh
./bin/lmx
./bin/lmx --host 127.0.0.1 --port 8090 --context 262144
```

Флаги: `--host` (по умолчанию `127.0.0.1`), `--port` (`8090`), `--context`
(`262144`, допустимо 2048..1048576), `--version` (`lmx <version>`). Готовность
пишется в stdout строкой JSON `{"event":"ready",...}`; после неё сервер слушает
порт.

Переменные окружения:

- `LMX_KV_Q8=1` - KV-кеш q8 вместо q4;
- `LMX_KVF16=1` - KV-кеш fp16;
- `LMX_STATS=1` - строка статистики генерации в stderr.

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

Затем:

```sh
pi --provider localmax --model qwen4-35b-a3b
```

## Ограничения

- Только macOS на Apple Silicon; CPU-fallback нет.
- Один запрос за раз: следующий ждёт завершения текущего.
- `POST /v1/chat/completions` принимает только `stream: true`.
- Инструменты доступны через поле `tools` в запросе.
- `temperature`, `top_p` и `tool_choice` из запроса не учитываются: выборка
  задаётся `reasoning_effort`.
