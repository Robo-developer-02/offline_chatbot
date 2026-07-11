#!/usr/bin/env bash
# Offline Speech-to-Speech Chatbot — Setup for Raspberry Pi 5 (64-bit OS)
# Stack: whisper.cpp (STT) + llama.cpp/Qwen2.5-1.5B-Instruct (LLM) + Piper (TTS)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "==> Installing system dependencies"
sudo apt update
sudo apt install -y build-essential cmake git curl unzip \
    portaudio19-dev alsa-utils python3-pip python3-venv

# -------------------------------------------------------------------
# 1. whisper.cpp (STT)
# -------------------------------------------------------------------
echo "==> Building whisper.cpp"
if [ ! -d whisper.cpp ]; then
    git clone https://github.com/ggml-org/whisper.cpp.git
fi
cd whisper.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --config Release
# base.en if English-only, or 'base' (multilingual) if you need Hindi too
./models/download-ggml-model.sh base.en
cd "$ROOT"

# -------------------------------------------------------------------
# 2. llama.cpp (LLM runtime) + Qwen2.5-1.5B-Instruct GGUF
# -------------------------------------------------------------------
echo "==> Building llama.cpp"
if [ ! -d llama.cpp ]; then
    git clone https://github.com/ggml-org/llama.cpp.git
fi
cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)" --config Release --target llama-server llama-cli
mkdir -p models
cd models
# Q4_K_M is a good speed/quality tradeoff on RPi5 (8GB recommended)
curl -L -o qwen2.5-1.5b-instruct-q4_k_m.gguf \
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
cd "$ROOT"

# -------------------------------------------------------------------
# 3. Piper (TTS)
# -------------------------------------------------------------------
echo "==> Installing Piper"
mkdir -p piper && cd piper
PIPER_ARCH="linux_aarch64"   # RPi5 is 64-bit ARM
curl -L -o piper.tar.gz \
    "https://github.com/rhasspy/piper/releases/latest/download/piper_${PIPER_ARCH}.tar.gz"
tar -xzf piper.tar.gz
# Note: the tarball extracts into a nested piper/piper/ subdirectory containing
# the actual binary + bundled .so libs (espeak-ng, onnxruntime, etc).
# English voice (medium quality, good balance for RPi5)
curl -L -o en_US-lessac-medium.onnx \
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
curl -L -o en_US-lessac-medium.onnx.json \
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"
cd "$ROOT"

# -------------------------------------------------------------------
# 4. Python deps
# -------------------------------------------------------------------
echo "==> Setting up Python venv"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install sounddevice numpy requests

echo ""
echo "==> Setup complete. Directory layout:"
echo "    $ROOT/whisper.cpp/build/bin/whisper-cli"
echo "    $ROOT/whisper.cpp/models/ggml-base.en.bin"
echo "    $ROOT/llama.cpp/build/bin/llama-server"
echo "    $ROOT/llama.cpp/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
echo "    $ROOT/piper/piper (binary) + en_US-lessac-medium.onnx"
echo ""
echo "Next: start the LLM server, then run speech_chatbot.py"
echo "  $ROOT/llama.cpp/build/bin/llama-server -m $ROOT/llama.cpp/models/qwen2.5-1.5b-instruct-q4_k_m.gguf -c 4096 --port 8080"