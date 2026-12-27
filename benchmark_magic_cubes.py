"""Reproducible ablation of magic_cubes_6.py (revision 1).
Run: python -u benchmark_magic_cubes.py --seconds 15
"""
import argparse
import time

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack
from magic_cubes_6 import build_model, decode_binary, verify, verify_candidate, canonical_square, cube_root, reconstruct

B = 36


def model(mode):
    c, integrality, bounds, constraint = build_model(B)
    A, lb, ub = constraint.A, constraint.lb, constraint.ub
    # In the original ordering: 36 cell equations, B root inequalities,
    # 13 magic equations, 30 modular equations, 4 symmetry inequalities.
    mod_start = 36 + B + 13
    mod_end = mod_start + 30
    s_idx = 36 * B
    assert A.shape == (119, 1329)
    if mode == "plain":
        # Remove precisely the modular equations and their auxiliary columns.
        keep = np.r_[0:mod_start, mod_end:A.shape[0]]
        n = s_idx + 1
        return (c[:n], integrality[:n],
                Bounds(bounds.lb[:n], bounds.ub[:n]),
                LinearConstraint(A[keep, :n], lb[keep], ub[keep]))
    if mode == "mod":
        return c, integrality, bounds, constraint
    if mode != "special":
        raise ValueError(mode)
    # q_i from the first six mod-7 line equations, for S % 7 = 6.
    # d_i = 6 + 7*q_i, q_i in {-1, 0}; exactly one q_i is zero.
    q = np.arange(s_idx + 3, s_idx + 9)
    assert np.all(bounds.lb[q] == -1) and np.all(bounds.ub[q] == 0)
    extra = np.zeros((7, len(c)))
    extra[0, q] = 1
    positive = [k-1 for k in range(1,B+1) if k**3 % 7 == 1]
    for i in range(6):
        for j in range(6):
            extra[i+1, (6*i+j)*B + np.array(positive)] = 1
        # count_positive(i) >= 6*(q_i + 1)
        extra[i+1, q[i]] = -6
    return c, integrality, bounds, LinearConstraint(
        vstack([A, csr_matrix(extra)], format="csr"),
        np.r_[lb, -5, np.full(6,6)],
        np.r_[ub, -5, np.full(6,np.inf)])


def run(mode, seconds):
    c, integrality, bounds, con = model(mode)
    print(f"\n=== {mode}: {con.A.shape[0]} rows, {len(c)} variables; "
          f"time_limit={seconds}s ===", flush=True)
    t = time.monotonic()
    res = milp(c, integrality=integrality, bounds=bounds, constraints=con,
               options={"time_limit":seconds,"presolve":True,"disp":True})
    elapsed = time.monotonic()-t
    print(f"RESULT mode={mode} elapsed={elapsed:.6f}s status={res.status} "
          f"scipy_nodes={getattr(res,'mip_node_count',None)}", flush=True)
    print(res.message, flush=True)
    if res.x is None:
        print("No candidate returned.", flush=True)
    else:
        roots, square, reason = verify_candidate(res.x[:36*B], B)
        print(f"Exact candidate verified={square is not None}; {reason}", flush=True)
        if square is not None:
            print(square, flush=True)


def positive_control(seconds):
    # A free (not fixed to a known arrangement) ordinary magic square,
    # same binary choices, all-different, all lines, modular inequalities
    # and D4 symmetry. First powers are a deliberate test relaxation.
    for n in (3, 4, 6):
        b=n*n
        c, integ, bounds, con=build_model(b,order=n,power=1)
        t=time.monotonic()
        res=milp(c,integrality=integ,bounds=bounds,constraints=con,
                 options={"time_limit":seconds,"presolve":True,"disp":False})
        print(f"POSITIVE_CONTROL order={n} power=1 free search "
              f"status={res.status} elapsed={time.monotonic()-t:.6f}s")
        if res.x is not None:
            square, why=decode_binary(res.x[:n*n*b],b,n)
            if square is None:
                raise AssertionError(why)
            ok,msg=verify(square,order=n,require_cubes=False)
            print(f"exact_check={ok}; {msg}; square={square}")
            if not ok:
                raise AssertionError(msg)
            if n == 6:
                from magic_cubes_6 import FREE
                assert reconstruct([square[i][j] for i,j in FREE]) == (square,sum(square[0]))
        else:
            print("No candidate returned.")
        print(res.message,flush=True)


def semimagic_control(seconds=5):
    """Cube-valued positive control: Morgenstern, Boyer JIS Fig. 15.
    Drop only diagonal sums; restrict domain to the known sixteen roots.
    """
    example = canonical_square([
        [16,20,18,192], [180,81,90,15],
        [108,135,150,9], [2,160,144,24]])
    domain = np.array(sorted(v for row in example for v in row),dtype=np.int64)
    S = 7095816
    n = 16*16
    equations, lo, hi = [], [], []
    def add(a,l,u):
        equations.append(a); lo.append(l); hi.append(u)
    def cell(i,j,weights):
        a=np.zeros(n)
        k=(4*i+j)*16
        a[k:k+16]=weights
        return a
    for i in range(4):
        for j in range(4):
            add(cell(i,j,np.ones(16)),1,1)
    for k in range(16):
        a=np.zeros(n); a[k::16]=1
        add(a,1,1)
    for i in range(4):
        add(sum(cell(i,j,domain**3) for j in range(4)),S,S)
    for j in range(4):
        add(sum(cell(i,j,domain**3) for i in range(4)),S,S)
    for i,j in ((0,3),(3,0),(3,3)):
        add(cell(i,j,domain)-cell(0,0,domain),1,np.inf)
    add(cell(3,0,domain)-cell(0,3,domain),1,np.inf)
    con=LinearConstraint(csr_matrix(equations),lo,hi)
    w=np.zeros(n)
    for i in range(4):
        for j in range(4):
            w[(4*i+j)*16+int(np.where(domain==example[i][j])[0][0])]=1
    def check(raw):
        indices,why=decode_binary(raw,16,4)
        assert indices is not None,why
        roots=[[int(domain[k-1]) for k in row] for row in indices]
        x=[[v**3 for v in row] for row in roots]
        assert len({v for row in x for v in row})==16
        assert all(cube_root(v) is not None for row in x for v in row)
        assert all(sum(row)==S for row in x)
        assert all(sum(x[i][j] for i in range(4))==S for j in range(4))
        diag=[sum(x[i][i] for i in range(4)),sum(x[i][3-i] for i in range(4))]
        print(f"exact_semimagic_check=True; S={S}; roots={roots}; diagonals={diag}; full_magic={verify(x,order=4)[0]}")
    for label,bounds in [("fixed witness",Bounds(w,w)),("free",Bounds(np.zeros(n),np.ones(n)))]:
        t=time.monotonic()
        result=milp(np.zeros(n),integrality=np.ones(n),bounds=bounds,constraints=con,
                    options={"time_limit":seconds,"presolve":True})
        print(f"CUBE_SEMIMAGIC_CONTROL {label}: status={result.status} elapsed={time.monotonic()-t:.6f}s")
        if result.x is not None:
            check(result.x)
        else:
            print("No candidate returned.")
        print(result.message,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds",type=float,default=15)
    parser.add_argument("--positive-seconds",type=float,default=5)
    args=parser.parse_args()
    print(f"NumPy {np.__version__}; SciPy {scipy.__version__}",flush=True)
    for mode in ("plain","mod","special"):
        run(mode,args.seconds)
    positive_control(args.positive_seconds)
    semimagic_control(args.positive_seconds)

if __name__=="__main__":
    main()
