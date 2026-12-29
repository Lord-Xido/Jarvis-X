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
if [ ! -f qwen-7b-q4_k_m.gguf ]; then
  df -h . /var/lib/docker
  free -h
  test "$(df -PB1 . | awk 'NR==2 {print $4}')" -ge 10737418240
  curl -fL --max-time 900 --retry 1 --retry-max-time 1800 https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/13fb94bfda8c8cf22497dc57b78f391a9acb426a/qwen2.5-coder-7b-instruct-q4_k_m.gguf -o qwen-7b-q4_k_m.gguf.part
  echo '509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c  qwen-7b-q4_k_m.gguf.part'|sha256sum -c -
  mv qwen-7b-q4_k_m.gguf.part qwen-7b-q4_k_m.gguf
fi
echo '509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c  qwen-7b-q4_k_m.gguf'|sha256sum -c -
