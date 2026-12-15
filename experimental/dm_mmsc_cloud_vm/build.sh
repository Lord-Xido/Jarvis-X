#!/bin/sh
set -eu
cd "$(dirname "$0")"
${CXX:-g++} -std=c++17 -O3 -pthread production.cpp panel.cpp -lcrypto -lsqlite3 -o production
${CXX:-g++} -std=c++17 -O3 -pthread upgrade.cpp panel.cpp -lcrypto -o upgrade
${CXX:-g++} -std=c++17 -O3 shard.cpp -o shard
if [ "${CUDA:-0}" = 1 ]; then
 nvcc -std=c++17 -O3 -c cuda_backend.cu -o cuda_backend.o
 ${CXX:-g++} -std=c++17 -O3 -pthread -DDM_CUDA production.cpp panel.cpp cuda_backend.o -L"${CUDA_HOME:-/usr/local/cuda}/lib64" -Wl,-rpath,"${CUDA_HOME:-/usr/local/cuda}/lib64" -lcudart -lcrypto -lsqlite3 -o production_cuda
fi
