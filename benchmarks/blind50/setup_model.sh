#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f llama.tar.gz ]; then
  curl -fL --max-time 180 --retry 1 https://github.com/ggml-org/llama.cpp/releases/download/b13805/llama-b13805-bin-ubuntu-x64.tar.gz -o llama.tar.gz.part
  echo '6c2631f792b1e86b9da1f8b9863b8013029a0a435f6091ce5f2c0c598261fad4  llama.tar.gz.part'|sha256sum -c -
  mv llama.tar.gz.part llama.tar.gz
fi
echo '6c2631f792b1e86b9da1f8b9863b8013029a0a435f6091ce5f2c0c598261fad4  llama.tar.gz'|sha256sum -c -
mkdir -p llama
tar -xzf llama.tar.gz -C llama
if [ ! -f qwen.gguf ]; then
  curl -fL --max-time 300 --retry 1 https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf -o qwen.gguf.part
  echo 'cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046  qwen.gguf.part'|sha256sum -c -
  mv qwen.gguf.part qwen.gguf
fi
echo 'cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046  qwen.gguf'|sha256sum -c -
