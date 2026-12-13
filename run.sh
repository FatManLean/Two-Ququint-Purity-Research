#!/bin/sh
set -eu
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-7}
python3 local.py
g++ -O3 -std=c++17 -fopenmp all.cpp -o all
./all
