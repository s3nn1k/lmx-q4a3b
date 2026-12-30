#!/bin/bash
# Установщик lmx-q4a3b: зависимости macOS, модель Qwen4-35B-A3B, сборка bin/lmx.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="$REPO_ROOT/.models/qwen4-35b-a3b"
WEIGHTS_URL="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS"
DRAFTER_URL="https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main"

log() { echo ""; echo "==> $*"; }

brew_ensure() {
    if brew list "$1" &>/dev/null; then
        echo "  up to date: $1"
    else
        brew install "$1" && echo "  installed: $1"
    fi
}

fetch() {
    local url="$1" path="$2" size="${3:-}"
    if [ -n "$size" ] && [ -f "$path" ] && [ "$(stat -f%z "$path")" = "$size" ]; then
        echo "  up to date: ${path#"$REPO_ROOT"/}"
        return
    fi
    echo "  download: ${path#"$REPO_ROOT"/}"
    mkdir -p "$(dirname "$path")"
    curl -L --fail --retry 3 -C - -o "$path" "$url"
    if [ -n "$size" ] && [ "$(stat -f%z "$path")" != "$size" ]; then
        echo "Неверный размер файла: ${path#"$REPO_ROOT"/} (ожидалось $size)" >&2
        exit 1
    fi
}

if [ "$(uname -s)" != "Darwin" ]; then
    echo "lmx-q4a3b поддерживается только на macOS." >&2
    exit 1
fi

if ! xcode-select -p &>/dev/null; then
    echo "Нужны Xcode Command Line Tools: xcode-select --install" >&2
    exit 1
fi

log "Homebrew..."
if ! command -v brew &>/dev/null; then
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi
if [ -x /opt/homebrew/bin/brew ]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
fi

log "Зависимости..."
brew_ensure glslang
brew_ensure molten-vk
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo &>/dev/null; then
    brew_ensure rust
fi

log "Модель (.models/qwen4-35b-a3b)..."
fetch "$WEIGHTS_URL/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" \
    "$MODEL_DIR/unsloth-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf" 12396617824
fetch "$WEIGHTS_URL/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf" \
    "$MODEL_DIR/unsloth-UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf" 11520258240
fetch "$DRAFTER_URL/config.json" "$MODEL_DIR/turbo/config.json" 2072
fetch "$DRAFTER_URL/model.safetensors" "$MODEL_DIR/turbo/model.safetensors" 790326352

log "Сборка..."
make -C "$REPO_ROOT" build

log "Готово! Запуск из корня репозитория: ./bin/lmx"
