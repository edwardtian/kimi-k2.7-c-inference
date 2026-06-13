#!/bin/bash
# Download Kimi K2.7 Code GGUF model
# Usage: ./download_model.sh [model]
# Models:
#   q2          - IQ2_XXS quant (81GB, for 96/128GB machines)
#   q4          - Q4_K quant (153GB, for 256GB+ machines)
#   default     - same as q2

set -e

MODEL=${1:-default}
MODEL_DIR="./gguf"
mkdir -p "$MODEL_DIR"

HF_BASE="https://huggingface.co/moonshotai/Kimi-K2.7-Code-gguf/resolve/main"

case "$MODEL" in
    q2|default)
        URL="$HF_BASE/Kimi-K2.7-Code-IQ2_XXS.gguf"
        FILE="gguf/Kimi-K2.7-Code-IQ2_XXS.gguf"
        ;;
    q4)
        URL="$HF_BASE/Kimi-K2.7-Code-Q4_K.gguf"
        FILE="gguf/Kimi-K2.7-Code-Q4_K.gguf"
        ;;
    *)
        echo "Unknown model: $MODEL"
        echo "Available: q2 (default), q4"
        exit 1
        ;;
esac

echo "Downloading $MODEL GGUF..."
echo "URL: $URL"
echo "File: $FILE"

# Resume download if partial exists
if [ -f "$FILE" ]; then
    echo "Resuming partial download..."
    curl -C - -L -o "$FILE" "$URL"
else
    curl -L -o "$FILE" "$URL"
fi

# Create symlink
ln -sf "$FILE" "kimi-k2.7.gguf"
echo "Symlink created: kimi-k2.7.gguf -> $FILE"
echo "Done."
