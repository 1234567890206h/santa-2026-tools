import os, json, glob
import pandas as pd

PZ = None
for p in glob.glob('/kaggle/input/**/puzzles.csv', recursive=True):
    PZ = p; break
puz = pd.read_csv(PZ)
P = {r.id: (json.loads(r.starting_values), set(json.loads(r.targets)), int(r.value_limit), int(r.registers)) for r in puz.itertuples()}

def check(pid, prog):
    sv, tg, lim, nr = P[pid]
    if not isinstance(prog, list) or len(prog) > 4096: return False
    reg = [None] * nr
    for k, v in enumerate(sv): reg[k] = v
    cov = set(v for v in sv if v in tg)
    for ins in prog:
        if not (isinstance(ins, list) and len(ins) == 4): return False
        op, i, j, d = ins
        if op not in ('+', '-', '*', '/'): return False
        if not all(isinstance(x, int) and 0 <= x < nr for x in (i, j, d)): return False
        a, b = reg[i], reg[j]
        if a is None or b is None: return False
        if op == '+': r = a + b
        elif op == '-':
            if a <= b: return False
            r = a - b
        elif op == '*': r = a * b
        else:
            if a % b: return False
            r = a // b
        if r < 1 or r > lim: return False
        reg[d] = r
        if r in tg: cov.add(r)
    return cov == tg

def prune(pid, prog):
    k = len(prog) - 1
    while k >= 0:
        t = prog[:k] + prog[k + 1:]
        if check(pid, t): prog = t
        k -= 1
    return prog

best = {}; src = {}
files = [f for f in glob.glob('/kaggle/input/**/*.csv', recursive=True) if os.path.basename(f) not in ('puzzles.csv', 'practice_puzzles.csv')]
for f in files:
    try:
        df = pd.read_csv(f)
    except Exception:
        continue
    if not {'id', 'program'} <= set(df.columns): continue
    ok = 0
    for pid, s in zip(df['id'], df['program']):
        if pid not in P: continue
        try: prog = json.loads(s)
        except Exception: continue
        if not check(pid, prog): continue
        ok += 1
        if pid not in best or len(prog) < len(best[pid]):
            best[pid] = prog; src[pid] = f
    tot = sum(len(json.loads(s)) for s in df['program']) if ok == len(df) else None
    print('source', f, 'valid', ok, 'total', tot)

assert set(best) == set(P), 'missing puzzles: %d' % (len(P) - len(best))
before = sum(len(v) for v in best.values())
for pid in best: best[pid] = prune(pid, best[pid])
after = sum(len(v) for v in best.values())
for pid in best: assert check(pid, best[pid]), pid
print('merged total before prune', before, 'after prune', after)
print('puzzles taken per source:', pd.Series(src).value_counts().to_dict())
out = pd.DataFrame({'id': list(P), 'program': [json.dumps(best[p], separators=(',', ':')) for p in P]})
out.to_csv('/kaggle/working/submission.csv', index=False)
print('FINAL TOTAL INSTRUCTIONS', after)
