#!/bin/sh
set -eu
src=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
trap 'exit 1' INT TERM
cd "$work"
compiler=${CXX:-g++}
build() {
    "$compiler" -std=c++17 -Wall -Wextra -Wpedantic -Werror -O3 "$src/$1" -o "$2"
}
build catechism360.cpp engine
build verify_all.cpp verify_all
./engine --base --selftest
./engine
./verify_all
python3 "$src/verify360.py"
python3 "$src/check_cli.py"
