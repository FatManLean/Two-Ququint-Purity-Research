#!/bin/sh
# Run from the repository root. Generated inputs and executables stay in a temporary directory.
set -eu
sha256sum -c SHA256SUMS
base=$(pwd)
tmp=$(mktemp -d "$base/scan.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
python3 "$base/independent_prep.py" > prep.out
cat prep.out
grep -Fxq 'canonical rows 316  eligible ordered 12191841  jobs 32232' prep.out
g++ -O3 -march=native -std=c++17 -fopenmp "$base/independent_scan.cpp" -o scan
OMP_NUM_THREADS=2 ./scan > result
cat result
tail -n +7 "$base/independent_scan.log" > expected
cmp result expected
head -n 17 result > support
cmp support "$base/cross.log"
echo 'All 17 support rows and both completion/scan summaries matched.'
# The optional sampling mode uses one shared random generator. Run it serially.
OMP_NUM_THREADS=1 ./scan validate > validate.txt
python3 - <<'PY'
import numpy as np
from pathlib import Path
w=np.exp(2j*np.pi/5)
def shift(A,i,j):
    return np.roll(A,(-j,-i),axis=(0,1))
def score(g):
    F=np.where(g<0,0,w**g)
    k=int(np.count_nonzero(F))
    d=k*(k-1)
    E=0.
    for i in (1,2):
        H=F*shift(F,i,0).conj()
        E+=(np.count_nonzero(H)-d/24)**2
        for s,t in [(1,0),(2,0)]+[(s,t) for t in (1,2) for s in range(5)]:
            E+=abs(np.vdot(shift(H,s,t),H))**2
    return k*k+d*d/12+24*E-2*k**4/25
errors=[]
for row in Path('validate.txt').read_text().splitlines():
    v,reported,*grid=row.split()
    assert v=='V' and len(grid)==25
    errors.append(abs(score(np.array(grid,dtype=int).reshape(5,5))-float(reported)))
assert errors and max(errors)<1e-6
print(len(errors),max(errors))
PY
