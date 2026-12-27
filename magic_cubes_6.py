"""Bounded search for a 6x6 magic square of distinct positive cubes.

Python 3.10+; pip install numpy scipy
Example: python magic_cubes_6.py --max-root 40 --seconds 30
"""
import argparse
import math
import time
from itertools import chain
from numbers import Integral

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

N = 6
def lines_for(n):
    return (
        [[(i, j) for j in range(n)] for i in range(n)]
        + [[(i, j) for i in range(n)] for j in range(n)]
        + [[(i, i) for i in range(n)], [(i, n-1-i) for i in range(n)]]
    )


LINES = lines_for(N)
FREE = [(i, j) for i in range(5) for j in range(5) if (i, j) != (3, 4)]


def cube_root(x):
    """Return exact positive integer cube root, or None."""
    if not isinstance(x, Integral) or x <= 0:
        return None
    x = int(x)
    lo, hi = 1, 1
    while hi**3 < x:
        hi *= 2
    while lo <= hi:
        mid = (lo + hi) // 2
        y = mid**3
        if y == x:
            return mid
        if y < x:
            lo = mid + 1
        else:
            hi = mid - 1
    return None


def verify(square, *, order=6, require_cubes=True):
    """Check exact line sums and distinctness. Ordinary mode is for tests only."""
    if len(square) != order or any(len(row) != order for row in square):
        return False, "wrong dimensions"
    values = list(chain.from_iterable(square))
    if any(not isinstance(x, Integral) or x <= 0 for x in values):
        return False, "non-positive or non-integer entry"
    if require_cubes and any(cube_root(x) is None for x in values):
        return False, "entry is not an exact cube"
    if len(set(values)) != order*order:
        return False, "duplicate entries"
    sums = [sum(int(square[i][j]) for i, j in line) for line in lines_for(order)]
    if len(set(sums)) != 1:
        return False, f"line sums differ: {sums}"
    return True, f"S = {sums[0]}"


def decode_binary(raw, B, order=6, tolerance=1e-5):
    """Return roots, or an exact reason that an assignment was rejected."""
    y = np.asarray(raw, dtype=float)
    if y.size != order*order*B:
        return None, "wrong binary assignment length"
    y = y.reshape(order, order, B)
    if not np.all(np.isfinite(y)):
        return None, "binary assignment contains NaN or infinity"
    rounded = np.rint(y)
    if np.any(np.abs(y-rounded) > tolerance):
        return None, "binary assignment has fractional values"
    if not np.all((rounded == 0) | (rounded == 1)):
        return None, "rounded binary assignment has values outside {0, 1}"
    if not np.all(rounded.sum(axis=2) == 1):
        return None, "cell does not select exactly one cube"
    return (np.argmax(rounded, axis=2)+1).tolist(), "binary assignment valid"


def verify_candidate(raw, B, *, reconstruct_fn=None):
    """Validate binary choices, cube square, bounds and reconstruction separately."""
    if reconstruct_fn is None:
        reconstruct_fn = reconstruct
    roots, why = decode_binary(raw, B)
    if roots is None:
        return None, None, why
    if any(not 1 <= r <= B for row in roots for r in row):
        return None, None, "root outside requested range"
    x = [[int(v)**3 for v in row] for row in roots]
    valid, msg = verify(x)
    if not valid:
        return None, None, msg
    rebuilt, S = reconstruct_fn([x[i][j] for i,j in FREE])
    if rebuilt != x:
        return None, None, "reconstruction from 24 free cells differs from candidate"
    if S != sum(x[0]):
        return None, None, "reconstructed magic sum differs from candidate"
    return roots, x, msg


def reconstruct(free):
    """Exact algebraic reconstruction from 24 integer cubed values."""
    if len(free) != 24:
        raise ValueError("expected 24 free values")
    x = [[0]*N for _ in range(N)]
    for (i, j), v in zip(FREE, free):
        x[i][j] = int(v)
    # x[3][4] is omitted from R1, C1, E, D.
    E = sum(x[i][5-i] for i in range(1, 5))
    S = sum(x[0][:5]) + sum(x[i][0] for i in range(5)) - E
    D = sum(x[i][i] for i in range(5))
    T0 = sum(x[i][j] for i, j in FREE)
    x[3][4] = 5*S - D - T0
    T = T0 + x[3][4]
    for i in range(5):
        x[i][5] = S - sum(x[i][:5])
    for j in range(5):
        x[5][j] = S - sum(x[i][j] for i in range(5))
    x[5][5] = T - 4*S
    return x, S


def build_model(B, *, order=6, power=3):
    """One-hot MILP embedding of the exact 24-dimensional parameterization."""
    if order < 3 or power not in (1, 3):
        raise ValueError("invalid test model parameters")
    if B < order*order:
        raise ValueError("max-root must be at least order squared")
    # Keep coefficients safely small for this numerical solver.
    if B > 100:
        raise ValueError("this implementation supports max-root <= 100")
    k = np.arange(1, B+1, dtype=np.int64)
    cubes = k**power
    lines = lines_for(order)
    cells = order*order
    n = cells*B + 1 + 2*(2+len(lines))
    s_idx = cells*B
    lower = np.zeros(n)
    upper = np.ones(n)
    min_total = sum(i**power for i in range(1, cells+1))
    max_total = sum(i**power for i in range(B-cells+1, B+1))
    s_min, s_max = (min_total+order-1)//order, max_total//order
    lower[s_idx], upper[s_idx] = s_min, s_max

    rows, lbs, ubs = [], [], []

    def unit(idx):
        v = np.zeros(n)
        v[idx] = 1
        return v

    def cell(i, j, weights):
        v = np.zeros(n)
        start = (order*i+j)*B
        v[start:start+B] = weights
        return v

    def add(v, lo=0, hi=0):
        rows.append(v)
        lbs.append(lo)
        ubs.append(hi)

    def combine(positions, weights=cubes):
        return sum((cell(i, j, weights) for i, j in positions), np.zeros(n))

    # Each cell chooses one cube; each root is used at most once.
    for i in range(order):
        for j in range(order):
            add(cell(i, j, np.ones(B)), 1, 1)
    for r in range(B):
        v = np.zeros(n)
        v[r:cells*B:B] = 1
        add(v, 0, 1)

    S = unit(s_idx)
    if order == 6:
        R1 = combine([(0,j) for j in range(5)])
        C1 = combine([(i,0) for i in range(5)])
        E = combine([(i,5-i) for i in range(1,5)])
        D = combine([(i,i) for i in range(5)])
        T0 = combine(FREE)
        T = T0 + cell(3,4,cubes)
        # 13 equations in x and S: exact reconstruction.
        add(S-R1-C1+E)
        add(cell(3,4,cubes)-5*S+D+T0)
        for i in range(5):
            add(combine([(i,j) for j in range(6)])-S)
        for j in range(5):
            add(combine([(i,j) for i in range(6)])-S)
        add(cell(5,5,cubes)-T+4*S)
    else:
        # Only used for small ordinary magic-square positive controls.
        for line in lines:
            add(combine(line)-S)

    # Redundant, but useful modular constraints with small coefficients.
    cursor = s_idx+1
    for m in (7,9):
        residues = cubes % m
        if power == 3:
            assert set(residues).issubset({0,1,m-1})
        signed = np.where(residues > m//2, residues-m, residues)
        r_idx, qs_idx = cursor, cursor+1
        cursor += 2
        lower[r_idx], upper[r_idx] = 0, m-1
        lower[qs_idx], upper[qs_idx] = s_min//m, s_max//m
        r = unit(r_idx)
        add(S-r-m*unit(qs_idx))
        for line in lines:
            # q_line = floor(signed_sum/m); in production it is -1 or 0.
            qi = cursor
            cursor += 1
            lower[qi] = (order*int(signed.min()))//m
            upper[qi] = (order*int(signed.max()))//m
            add(combine(line,signed)-r-m*unit(qi))
    assert cursor == n

    # Break only rotations and reflections: every solution has such an image.
    a = cell(0,0,k)
    for i,j in [(0,order-1),(order-1,0),(order-1,order-1)]:
        add(cell(i,j,k)-a, 1, np.inf)
    add(cell(order-1,0,k)-cell(0,order-1,k), 1, np.inf)

    constraints = LinearConstraint(csr_matrix(np.vstack(rows)), lbs, ubs)
    return np.zeros(n), np.ones(n), Bounds(lower,upper), constraints


def canonical_square(square):
    """D4 representative satisfying the four corner inequalities."""
    a = np.asarray(square)
    for k in range(4):
        r = np.rot90(a, k)
        for t in (r, r.T):
            if t[0,0] == min(t[0,0], t[0,-1], t[-1,0], t[-1,-1]) and t[0,-1] < t[-1,0]:
                return t.tolist()
    raise AssertionError("no canonical representative")


def encode_known_ordinary(square):
    """Exact feasible witness for an ordinary (test-only) model."""
    order = len(square)
    B = order*order
    c, integrality, bounds, constraints = build_model(B, order=order, power=1)
    w = np.zeros(len(c), dtype=np.int64)
    for i, row in enumerate(square):
        for j, v in enumerate(row):
            w[(i*order+j)*B+v-1] = 1
    S = sum(square[0])
    cursor = order*order*B
    w[cursor] = S
    cursor += 1
    for m in (7,9):
        r = S % m
        w[cursor:cursor+2] = [r, S//m]
        cursor += 2
        for line in lines_for(order):
            vals = [square[i][j] % m for i,j in line]
            d = sum(v-m if v>m//2 else v for v in vals)
            assert (d-r) % m == 0
            w[cursor] = (d-r)//m
            cursor += 1
    assert cursor == len(c)
    assert np.all(w >= bounds.lb) and np.all(w <= bounds.ub)
    Ax = constraints.A.astype(np.int64) @ w
    assert np.all(Ax >= constraints.lb) and np.all(Ax <= constraints.ub)
    return w, (c, integrality, bounds, constraints)


def self_test():
    examples = [
        [[8,1,6], [3,5,7], [4,9,2]],
        [[16,2,3,13], [5,11,10,8], [9,7,6,12], [4,14,15,1]],
        [[35,1,6,26,19,24], [3,32,7,21,23,25],
         [31,9,2,22,27,20], [8,28,33,17,10,15],
         [30,5,34,12,14,16], [4,36,29,13,18,11]],
    ]
    for example, expected in zip(examples, (15,34,111)):
        n = len(example)
        example = canonical_square(example)
        assert verify(example, order=n, require_cubes=False) == (True, f"S = {expected}")
        assert not verify(example, order=n)[0]
        w, model = encode_known_ordinary(example)
        assert decode_binary(w[:n**4], n*n, n)[0] == example
        if n == 6:
            assert reconstruct([example[i][j] for i,j in FREE]) == (example, expected)
        # Fix the known assignment: solver must accept all model constraints.
        c, integrality, bounds, constraints = model
        res = milp(c, integrality=integrality, bounds=Bounds(w,w),
                   constraints=constraints, options={"time_limit":5})
        assert res.status == 0, res.message
        # Perturb one value by swapping two distinct cells, keeping all-different.
        broken = [r[:] for r in example]
        broken[0][0], broken[0][1] = broken[0][1], broken[0][0]
        assert not verify(broken, order=n, require_cubes=False)[0]
        print(f"PASS: ordinary {n}x{n}, S={expected}; all model rows, bounds, fixed MILP; corrupted square rejected")
    assert all(cube_root(i**3) == i for i in range(1,101))
    assert all(cube_root(x) is None for x in [-8,0,2,9,26,28])
    assert not verify([[1]*6 for _ in range(6)])[0]
    assert not verify([[(6*i+j+1)**3 for j in range(6)] for i in range(6)])[0]
    # One-hot negative controls: sum 1 is not sufficient for binary values.
    y = np.zeros((6,6,36))
    y[:,:,0] = 1
    assert decode_binary(y,36)[0] is not None
    y[0,0,0], y[0,0,1] = 2, -1
    assert "outside" in decode_binary(y,36)[1]
    y[0,0,0], y[0,0,1] = 0.5, 0.5
    assert "fractional" in decode_binary(y,36)[1]
    y[0,0,0], y[0,0,1] = 1, 1
    assert "exactly one" in decode_binary(y,36)[1]
    y[0,0,0] = np.nan
    assert "NaN" in decode_binary(y,36)[1]
    print("PASS: exact cube tests, binary decoding, invalid cube squares.")
    # No known valid 6x6 cube square is used as a positive end-to-end control.



def search(B, seconds):
    c, integrality, bounds, constraints = build_model(B)
    print(f"Root range: 1..{B}; time limit: {seconds:g} s; "
          f"variables: {len(c)}; constraints: {constraints.A.shape[0]}", flush=True)
    t0 = time.monotonic()
    res = milp(c, integrality=integrality, bounds=bounds,
               constraints=constraints,
               options={"time_limit": seconds, "presolve": True, "disp": True})
    print(f"Elapsed solver call: {time.monotonic()-t0:.3f} s")
    print(f"Solver status {res.status}: {res.message}")
    nodes = getattr(res, "mip_node_count", None)
    print(f"MIP nodes (SciPy result): {nodes if nodes is not None else 'not returned; see HiGHS log'}")
    if res.x is None:
        print("No candidate returned. No claim about unrestricted existence.")
        return
    roots, x, msg = verify_candidate(res.x[:36*B], B)
    if roots is None:
        print("Candidate rejected:", msg)
        return
    print("VERIFIED solution:", msg)
    print("Roots:")
    for row in roots:
        print(*row)
    print("Cubes:")
    for row in x:
        print(*row)
    print("All 14 sums:", [sum(x[i][j] for i,j in line) for line in LINES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-root", type=int, default=40)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    print(f"NumPy {np.__version__}; SciPy {scipy.__version__}", flush=True)
    self_test()
    if not args.test_only:
        if not math.isfinite(args.seconds) or args.seconds <= 0:
            parser.error("--seconds must be positive and finite")
        search(args.max_root, args.seconds)


if __name__ == "__main__":
    main()
