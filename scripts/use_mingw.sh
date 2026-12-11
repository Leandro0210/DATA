#!/usr/bin/env bash
# Source in Git Bash before build/test/run; optional first argument is MinGW bin.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo 'Use: source scripts/use_mingw.sh [MinGW bin directory]' >&2
    exit 2
fi
if [[ ! -x "${1:-/c/mingw64/bin}/g++.exe" ]]; then
    echo "MinGW g++.exe not found in ${1:-/c/mingw64/bin}" >&2
    return 1
fi
export PATH="${1:-/c/mingw64/bin}:$PATH"
hash -r
