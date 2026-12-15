#!/bin/sh
set -eu
cd "$(dirname "$0")"
g++ -std=c++17 -O2 -pthread vm.cpp panel.cpp -lcrypto -o vm
