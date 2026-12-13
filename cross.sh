#!/bin/sh
set -eu
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-7}
python3 prepare.py
sha256sum -c SHA256SUMS
g++ -std=c++17 -O3 -fopenmp check.cpp -o check
./check
