"""Hidden-base detector for Santa 2026 (Kaggle: santa-2026-hidden-bases-missing-in-518-puzzles).
A target T "lies on base B" if T = q*B + r with 1 <= q <= QMAX and |r| <= RMAX (r may be negative).
Detection:
  1) continued-fraction convergents p/q of Tj/Ti (q, p small) -> interval of B consistent with both residuals;
  2) GCD trick: g = gcd(Ti, Tj) large -> exact base (r = 0) with possibly large multipliers;
  3) greedy selection of bases by number of targets explained (support >= 2, q >= 2 for at least one).
usage: python3 bases.py puzzles.txt [RMAX] [QMAX]  -> prints 'id nb B..' lines + explanations on stderr
"""
import sys, math
from math import gcd

QMAX = 64          # multiplier bound for convergents
KMAX = 4096        # multiplier bound when checking support of a found base
RMAX = 1 << 16     # residual bound
RELSHIFT = 8       # residual must also be <= B/2^RELSHIFT (keeps small-valued puzzles honest)
GMIN_BITS = 999 if __import__('os').environ.get('NOGCD') else 12     # gcd bases must have at least this many bits


def parse(line):
    t = line.split(); pid = t[0]; ns = int(t[1]); S = list(map(int, t[2:2 + ns]))
    k = 2 + ns; nt = int(t[k]); T = list(map(int, t[k + 1:k + 1 + nt])); LIM = int(t[k + 1 + nt])
    return pid, S, T, LIM


def convergents(a, b, qmax, pmax):
    """convergents p/q of b/a (b > a)"""
    p0, q0, p1, q1 = 0, 1, 1, 0
    x, y = b, a
    out = []
    while y:
        c = x // y; x, y = y, x - c * y
        p0, p1 = p1, c * p1 + p0
        q0, q1 = q1, c * q1 + q0
        if q1 > qmax or p1 > pmax: break
        out.append((p1, q1))
    return out


def explain(t, B, rmax=RMAX, kmax=KMAX):
    """return (k, r) with t = k*B + r, |r| minimal, if within bounds"""
    if B <= 1: return None
    k = (t + B // 2) // B
    if k < 1: return None
    if k > kmax:
        if t % B == 0 and k < (1 << 24): return k, 0   # exact gcd-type base
        return None
    r = t - k * B
    if abs(r) > min(rmax, max(64, B >> RELSHIFT)): return None
    return k, r


def support(T, B, rmax=RMAX):
    s = {}
    for t in T:
        e = explain(t, B, rmax)
        if e: s[t] = e
    return s


def candidates(T, rmax=RMAX, qmax=QMAX):
    T = sorted(set(T)); cands = set()
    n = len(T)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = T[i], T[j]
            # skip clusters (b - a tiny): handled by q=1 additive steps already
            for p, q in convergents(a, b, qmax, KMAX):
                if p == q: continue
                lo = max(-(-(a - rmax) // q), -(-(b - rmax) // p))
                hi = min((a + rmax) // q, (b + rmax) // p)
                if lo > hi or hi < 2: continue
                # pick B in [lo,hi] minimising |a-qB| + |b-pB| (piecewise linear: test ends + roots)
                best = None
                for B in {lo, hi, max(lo, min(hi, a // q)), max(lo, min(hi, b // p)),
                          max(lo, min(hi, (a + b) // (p + q)))}:
                    c = abs(a - q * B) + abs(b - p * B)
                    if best is None or c < best[0]: best = (c, B)
                B = best[1]
                if B >= 2 and (q > 1 or p > 1) and not __import__('os').environ.get('NOCF'): cands.add(B)
            g = gcd(a, b)
            if g.bit_length() >= GMIN_BITS and g != a and g < a:
                cands.add(g)
    return cands


def null_bits(T):
    return max(T).bit_length()


def info_gain(t, B, k, r):
    """bits saved by writing t as k*B+r instead of from scratch"""
    return math.log2(t) - math.log2(k) - math.log2(2 * abs(r) + 1) - 1


def base_gain(B, sp, covered=()):
    """only one target per multiplier k counts (a cluster near k*B is one coincidence, not many)"""
    best = {}
    for t, (k, r) in sp.items():
        if t in covered: continue
        best[k] = max(best.get(k, 0.0), info_gain(t, B, k, r))
    return sum(best.values()) - math.log2(B)


def n_mult(sp, covered=()):
    return len({k for t, (k, r) in sp.items() if t not in covered})


MIN_GAIN = 16.0


def detect(S, T, LIM, rmax=RMAX, qmax=QMAX, min_support=2, min_gain=None):
    """greedy base selection; returns list of (B, {t:(k,r)})"""
    Tn = sorted(set(T) - set(S))
    if len(Tn) < 2: return []
    cs = candidates(Tn, rmax, qmax)
    scored = []
    for B in cs:
        sp = support(Tn, B, rmax)
        # a base only matters if it explains >= 2 targets, and at least one with k >= 2
        sp = {t: kr for t, kr in sp.items() if info_gain(t, B, *kr) > 0}
        if n_mult(sp) < min_support or all(k == 1 for k, r in sp.values()): continue
        # B must not be a target itself (then it is free already) -> still useful but mark
        scored.append((B, sp))
    chosen = []; covered = set()
    while scored:
        mg = MIN_GAIN if min_gain is None else min_gain
        scored.sort(key=lambda x: -base_gain(x[0], x[1], covered))
        B, sp = scored[0]
        gain = set(sp) - covered
        if n_mult(sp, covered) < min_support or base_gain(B, sp, covered) < mg: break
        chosen.append((B, sp)); covered |= set(sp)
        scored = [x for x in scored[1:] if not (x[0] % B == 0 or B % x[0] == 0) or n_mult(x[1], covered) >= min_support]
    return chosen



# PLAN 19: santa_exp_20261204_plan19_bases-check  (Santa only)
import glob, json, os, pandas as pd
IN='/kaggle/input'
pz=pd.read_csv(glob.glob(IN+'/**/puzzles.csv',recursive=True)[0])
P={r.id:(json.loads(r.starting_values),json.loads(r.targets),int(r.value_limit),int(r.registers)) for r in pz.itertuples()}
def vals(pid,prog):
    sv=P[pid][0]; reg=list(sv)+[None]*(48-len(sv)); out=set(sv)
    for op,i,j,d in prog:
        a,b=reg[i],reg[j]; v=a+b if op=='+' else a-b if op=='-' else a*b if op=='*' else a//b; reg[d]=v; out.add(v)
    return out
best={}
for f in glob.glob(IN+'/**/*.csv',recursive=True):
    if os.path.basename(f) in ('puzzles.csv','practice_puzzles.csv','sample_submission.csv'): continue
    try: df=pd.read_csv(f,usecols=['id','program'])
    except Exception: continue
    for pid,s in zip(df['id'],df['program']):
        if pid not in P: continue
        try: pr=json.loads(s)
        except Exception: continue
        if pid not in best or len(pr)<len(best[pid]): best[pid]=pr
print('programs',len(best),'total',sum(len(v) for v in best.values()),flush=True)
absent=0; nb=0; rows=[]
for pid,(S,T,LIM,NR) in P.items():
    if pid not in best: continue
    try: ch=detect(S,T,LIM)
    except Exception as e: continue
    if not ch: continue
    V=vals(pid,best[pid]); miss=[]
    for B,sp in ch:
        nb+=1
        if not any(k*B in V for k in range(1,17)): miss.append(B)
    if miss: absent+=1
    rows.append((pid,len(ch),len(miss),len(best[pid])))
pd.DataFrame(rows,columns=['id','n_bases','n_absent','len']).to_csv('/kaggle/working/plan19_bases.csv',index=False)
print('PLAN 19: puzzles with bases',len(rows),'bases',nb,'puzzles with an ABSENT base',absent,'-> pass' if absent>=30 else '-> cancel')
