#!/bin/sh
# First implementation at cutoff 21/250. Run from this folder. Allow about 30 minutes on two cores.
set -eu
here=$(pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 local32.py
cd "$tmp"
PYTHONPATH="$here/.." PYTHONDONTWRITEBYTECODE=1 python3 "$here/prepare84.py"
cmp groups84 "$here/../groups"
mv groups84 groups
g++ -O3 -std=c++17 -fopenmp "$here/all84.cpp" -o all84
./all84
