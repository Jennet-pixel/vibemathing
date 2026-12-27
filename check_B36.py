from itertools import combinations

S = sum(k**3 for k in range(1, 37)) // 6
P = [k for k in range(1, 37) if k**3 % 7 == 1]
candidates = [(row, sum(k**3 for k in row)) for row in combinations(P, 6)]
print("Initial", len(candidates))
for m in (9, 8, 13, 19):
    candidates = [(row, total) for row, total in candidates if total % m == S % m]
    print("mod", m, len(candidates))
    if len(candidates) <= 2:
        print(candidates)
assert not candidates
