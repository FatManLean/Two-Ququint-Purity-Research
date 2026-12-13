"""Reverse coverage audit. Run beside groups and combined with Python 3 and NumPy."""
from itertools import product, combinations_with_replacement, islice
from collections import defaultdict
from math import factorial, prod
import numpy as np

def transform(row, scale=1, shift=0, multiplier=1, quadratic=0, slope=0, constant=0):
    result = []
    for x in range(5):
        phase = row[(scale*x + shift) % 5]
        result.append(-1 if phase < 0 else (multiplier*phase + quadratic*x*x + slope*x + constant) % 5)
    return tuple(result)

def profile(row):
    values = [sum(a >= 0 for a in row)]
    for u,v in [(1,1),(1,2),(2,2)]:
        counts = [0]*5
        for i in range(5):
            a,b,c,d = [row[(i+j)%5] for j in [0,u,v,u+v]]
            if min(a,b,c,d) >= 0:
                counts[(a+d-b-c)%5] += 1
        values.extend(counts)
    for step in (1,2):
        values.append(sum(row[i]>=0 and row[(i+step)%5]>=0 for i in range(5)))
    return tuple(values)

raw = defaultdict(set)
for row in product(range(-1,5),repeat=5):
    raw[profile(row)].add(row)
labels = []
with open("groups") as file:
    assert int(next(file)) == len(raw) == 55
    for line in file:
        *key, size = map(int,line.split())
        key = tuple(key)
        labels.append(key)
        rows = [tuple(map(int,next(file).split())) for _ in range(size)]
        for fix_translation in [False,True]:
            # Undo each permitted gauge by restoring all translations and affine phases.
            reached = set()
            for minimal, orbit, *row in rows:
                if fix_translation and not minimal:
                    continue
                for shift, slope, constant in product(range(5) if fix_translation else [0],range(5),range(5)):
                    reached.add(transform(row,shift=shift,slope=slope,constant=constant))
            assert reached == raw[key]
assert set(labels)==set(raw)
# Either two chosen translation values or two chosen slopes can be set freely.
for i in range(5):
    for j in range(i+1,5):
        assert len({((a*i+b)%5,(a*j+b)%5) for a,b in product(range(5),repeat=2)}) == 25
# All row constants appear as a quadratic plus the two searched coefficients.
assert len({tuple(sum(c*y**i for i,c in enumerate(coeff))%5 for y in range(5))
            for coeff in product(range(5),repeat=5)}) == 3125
print("All 7776 raw rows recovered",flush=True)
# Full ordered list of profile tuples, including those with repeated entries.
jobs = np.loadtxt('combined',dtype=np.int64)
assert jobs.shape==(32232,5)
covered = np.zeros(55**5,dtype=bool)
powers = 55**np.arange(5,dtype=np.int64)
lookup = {p:i for i,p in enumerate(labels)}
for scale,sign,q in product(range(1,5),[1,-1],range(5)):
    mapping = []
    for key in labels:
        images = {lookup[profile(transform(row,scale,0,sign,q))] for row in raw[key]}
        assert len(images)==1
        mapping.append(images.pop())
    assert len(set(mapping))==55
    images = np.asarray(mapping)[jobs]
    for a,b in product(range(1,5),range(5)):
        covered[images[:,(a*np.arange(5)+b)%5] @ powers] = True
# Count all orders meeting the collinear cutoff by multinomial weights.
# Use an upper enclosure for sqrt(5) times positive coefficients to check
# that every marked tuple is admissible, and a lower one for all multisets.
def possible(indices, direction):
    total = np.asarray(labels,dtype=np.int64)[indices].sum(axis=1)
    k = total[:,0]
    d = k*(k-1)
    h = total[:,1:16].reshape(-1,3,5)
    def dot(r):
        return (h*np.roll(h,r,axis=2)).sum(axis=2) @ np.array([1,2,1])
    delta = dot(1)-dot(2)
    unit = 1000000
    twice = (2*dot(0)-dot(1)-dot(2))*unit + delta*2236068 + direction*abs(delta)
    score = 600*k*k-48*k**4+50*d*d+25*((24*total[:,16:]-d[:,None])**2).sum(axis=1)
    return (k>=9)&(score*unit+7200*twice<=0)
assert possible(jobs,1).all()
expected = 0
source = combinations_with_replacement(range(55),5)
while batch := list(islice(source, 50000)):
    indices = np.asarray(batch)
    for ids in indices[possible(indices,-1)]:
        expected += 120 // prod(factorial(n) for n in np.unique(ids,return_counts=True)[1])
actual = int(covered.sum())
print("Ordered profiles covered",actual,"of",expected)
assert actual==expected
