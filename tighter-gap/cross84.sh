#!/bin/sh
# Second implementation at cutoff 21/250. Run from this folder. Allow about 20 minutes on two cores.
set -eu
here=$(pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
python3 "$here/prep84.py"
g++ -O3 -march=native -std=c++17 -fopenmp "$here/scan84.cpp" -o scan84
./scan84
