# Santa 2026: large-scale triwalk runner (Kaggle CPU, offline). Run one notebook per shard: P16_SHARD=0..P16_NSHARD-1
# Kaggle notebook: https://www.kaggle.com/code/mohammedhasanabdulla/santa-2026-triwalk-runner-shards-checkpoints
# Engine: triwalk.cpp by goodpjw2008 (Apache-2.0), unchanged; this driver is ours.
import os, glob, json, time, random, subprocess, csv, threading, collections, hashlib
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

SHARD = int(os.environ.get('P16_SHARD', __SHARD__)); NSHARD = int(os.environ.get('P16_NSHARD', 3))
ROUND = os.environ.get('P16_ROUND', 'r1')
TOTAL_SEC = float(os.environ.get('P16_TOTAL_SEC', 11.0 * 3600))       # stop launching new walks after this
SECS = {60: 30, 100: 45, 150: 60, 200: 90, 9999: 120}                  # walk length by program length (upper bound -> seconds)
SECS_SCALE = float(os.environ.get('P16_SECS_SCALE', 1.0))
CFG = ["--cap 1 --T 0.2 --rb 0.6 --deep 0.1", "--cap 1 --T 0.2 --rb 0.85 --deep 0.4", "--cap 2 --T 0.2 --rb 0.6 --deep 0.1",
       "--cap 2 --T 0.2 --rb 0.85 --deep 0.4", "--cap 3 --T 0.2 --rb 0.85 --deep 0.2", "--cap 2 --T 0.2 --rb 0.85 --deep 0",
       "--rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005", "--rb 0.85 --deep 0.4 --pu0 0.02 --pu1 0.0005"]   # last two = annealing (best in the author's log)
IN = os.environ.get('P16_INPUT', '/kaggle/input'); OUT = os.environ.get('P16_OUT', '/kaggle/working')
T0 = time.time(); rng = random.Random(1000 + SHARD)

# ---------- engine
SRC = (glob.glob(os.path.join(OUT, 'triwalk.cpp')) + glob.glob(IN + '/**/triwalk.cpp', recursive=True))[0]
EXE = '/tmp/triwalk'
subprocess.run(['g++', '-O3', '-march=native', '-std=c++20', '-o', EXE, SRC], check=True)

# ---------- puzzles + exact referee (same rules as santa_merge.py)
pz = pd.read_csv(glob.glob(IN + '/**/puzzles.csv', recursive=True)[0])
P = {r.id: (json.loads(r.starting_values), json.loads(r.targets), int(r.value_limit), int(r.registers)) for r in pz.itertuples()}
def check(pid, prog):
    sv, tg, lim, nr = P[pid]; tg = set(tg)
    if not isinstance(prog, list) or len(prog) > 4096: return False
    reg = [None] * nr
    for k, v in enumerate(sv): reg[k] = v
    cov = set(v for v in sv if v in tg)
    for ins in prog:
        if not (isinstance(ins, list) and len(ins) == 4): return False
        op, i, j, d = ins
        if op not in ('+', '-', '*', '/') or not all(isinstance(x, int) and 0 <= x < nr for x in (i, j, d)): return False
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
def mids(pid, prog):
    sv, tg, lim, nr = P[pid]; reg = list(sv) + [None] * (nr - len(sv)); out = set(); T = set(tg)
    for op, i, j, d in prog:
        a, b = reg[i], reg[j]; v = a + b if op == '+' else a - b if op == '-' else a * b if op == '*' else a // b
        reg[d] = v
        if v not in T: out.add(v)
    return out

# ---------- seeds: best per puzzle over every attached CSV; all other close programs become lineages (external data)
best, cands = {}, collections.defaultdict(dict)
for f in glob.glob(IN + '/**/*.csv', recursive=True):
    if os.path.basename(f) in ('puzzles.csv', 'practice_puzzles.csv', 'sample_submission.csv'): continue
    try: df = pd.read_csv(f)
    except Exception: continue
    if not {'id', 'program'} <= set(df.columns): continue
    for pid, s in zip(df['id'], df['program']):
        if pid not in P: continue
        try: pr = json.loads(s)
        except Exception: continue
        key = hashlib.md5(json.dumps(pr).encode()).hexdigest()
        if key in cands[pid] or not check(pid, pr): continue
        cands[pid][key] = pr
        if pid not in best or len(pr) < len(best[pid]): best[pid] = pr
assert set(best) == set(P), 'missing puzzles: %d' % (len(P) - len(best))
BASE_TOTAL = sum(len(v) for v in best.values()); print('seed total', BASE_TOTAL, flush=True)

# equal-length variants (V) and hot list from earlier rounds (outputs of earlier shard notebooks attached as input)
arch = collections.defaultdict(list); hot = set()
for f in glob.glob(IN + '/**/plan16_variants_*.jsonl', recursive=True):
    for ln in open(f):
        try: r = json.loads(ln)
        except Exception: continue
        k = r.get('k')
        if k in P and len(r['p']) == len(best[k]) and r['p'] != best[k] and check(k, r['p']): arch[k].append(r['p'])
for f in glob.glob(IN + '/**/plan16_improved_*.csv', recursive=True):
    try: hot |= set(pd.read_csv(f)['id'])
    except Exception: pass
for k in arch: arch[k] = arch[k][-20:]
# lineages: within +1 instruction of the best and sharing < 70% of the intermediate values (excess >= 2 almost never wins)
lin = collections.defaultdict(list)
for k, d in cands.items():
    if len(best[k]) < 20: continue
    bm = mids(k, best[k])
    for pr in d.values():
        if pr is best[k] or len(pr) > len(best[k]) + 1: continue
        m = mids(k, pr)
        if m and len(m & bm) / max(1, min(len(m), len(bm))) < 0.7: lin[k].append(pr)

# ---------- priority (hit rate per run from the author's log anneal_by_size.csv, x3 for puzzles that just changed)
def bucket_rate(n): return 0.0 if n < 60 else 0.58 if n < 100 else 0.59 if n < 150 else 0.48 if n < 200 else 0.27
def secs_for(n):
    for ub, s in sorted(SECS.items()):
        if n < ub: return s * SECS_SCALE
def narrow60(k):
    sv, tg, lim, nr = P[k]; mb = max(tg).bit_length()
    return lim.bit_length() >= 56 and all(mb - t.bit_length() <= 4 for t in tg)
SKIP = set('scored_%04d' % i for i in [5, 9, 14, 19, 21, 24, 27, 29, 32, 35, 46, 50, 55, 56, 61, 65, 66, 72, 82, 84, 85, 86, 91, 92, 95, 97, 103, 113, 121, 124, 125, 126, 127, 128, 130, 134, 136, 137, 147, 149, 151, 153, 169, 175, 176, 181, 187, 196, 200, 211, 212, 213, 221, 222, 225, 233, 237, 241, 250, 252, 266, 271, 272, 278, 282, 289, 296, 299, 300, 301, 307, 308, 320, 340, 343, 347, 348, 350, 362, 365, 368, 376, 377, 387, 388, 390, 392, 393, 395, 396, 399, 401, 404, 409, 419, 425, 431, 443, 455, 461, 464, 472, 473, 474, 485, 487, 490, 492, 495, 500, 503, 515, 519, 532, 537, 539, 541, 542, 545, 548, 550, 554, 556, 559, 560, 562, 564, 566, 567, 578, 583, 584, 595, 596, 597, 598, 600, 602, 611, 613, 614, 617, 618, 620, 623, 624, 630, 635, 637, 639, 650, 654, 656, 657, 665, 668, 672, 676, 684, 686, 697, 701, 709, 711, 720, 721, 723, 727, 733, 735, 738, 749, 755, 768, 769, 777, 798, 801, 810, 811, 818, 821, 822, 828, 830, 842, 846, 851, 858, 863, 866, 867, 868, 873, 874, 877, 880, 882, 883, 887, 890, 892, 897, 898, 901, 908, 910, 911, 913, 914, 922, 926, 928, 931, 937, 938, 943, 945, 957, 958, 962, 971, 973, 976, 981, 999])
TRACKA = set('scored_%04d' % i for i in [12, 59, 62, 71, 76, 81, 89, 110, 141, 142, 157, 158, 160, 161, 193, 205, 206, 229, 236, 275, 290, 293, 329, 332, 337, 353, 360, 367, 379, 382, 407, 415, 426, 429, 433, 438, 440, 451, 462, 466, 468, 479, 488, 489, 491, 504, 513, 527, 528, 533, 549, 558, 587, 592, 601, 605, 608, 615, 622, 632, 642, 644, 662, 666, 679, 691, 694, 698, 716, 724, 734, 737, 739, 740, 757, 764, 778, 783, 802, 817, 829, 833, 838, 843, 849, 860, 861, 864, 903, 907, 915, 940, 948, 953, 960, 963, 965, 969, 979, 980])
def weight(k):
    n = len(best[k]); w = bucket_rate(n) / secs_for(n)
    if k in TRACKA: w *= 2
    if k in hot: w *= 3
    if narrow60(k): w *= 1.5
    if arch[k] or lin[k]: w *= 1.2
    return w
order = sorted((k for k in P if len(best[k]) >= 60 and k not in SKIP), key=lambda k: -weight(k))
mine = [k for i, k in enumerate(order) if i % NSHARD == SHARD]
print('shard', SHARD, 'puzzles', len(mine), 'hot', len(hot & set(mine)), 'with variants', sum(1 for k in mine if arch[k]), 'with lineages', sum(1 for k in mine if lin[k]), flush=True)

# ---------- walking
lock = threading.Lock(); tries = collections.Counter(); improved = {}; stats = []
def encode(k, prog):
    sv, tg, lim, nr = P[k]
    return ' '.join(map(str, ['P', k, len(sv), *sv, len(tg), *tg, lim, nr, len(prog)])) + '\n' + ''.join('%s %d %d %d\n' % tuple(x) for x in prog)
def parse(txt):
    L = txt.split('\n'); i = 0; res = []
    while i < len(L):
        t = L[i].split()
        if t and t[0] in ('R', 'V'):
            n = int(t[3]); res.append((t[0], [[o, int(a), int(b), int(d)] for o, a, b, d in (l.split() for l in L[i + 1:i + 1 + n])])); i += n + 1
        else: i += 1
    return res
def pick():
    with lock:
        ws = [weight(k) / (1 + 0.02 * tries[k]) for k in mine]
        k = rng.choices(mine, weights=ws)[0]; tries[k] += 1
        u = rng.random()
        if arch[k] and u < 0.5: src, prog = 'V', rng.choice(arch[k])
        elif lin[k] and u < 0.65: src, prog = 'L', rng.choice(lin[k])
        else: src, prog = 'B', best[k]
        return k, src, prog, rng.choice(CFG), rng.randrange(1, 10**9)
def worker(wi):
    while time.time() - T0 < TOTAL_SEC:
        k, src, prog, cfg, seed = pick(); s = secs_for(len(best[k])); t1 = time.time()
        if time.time() - T0 + s > TOTAL_SEC: break
        try: r = subprocess.run([EXE, '--time', '%.0f' % s, '--seed', str(seed)] + cfg.split(), input=encode(k, prog), capture_output=True, text=True, timeout=s * 4 + 60)
        except subprocess.TimeoutExpired: continue
        n0 = len(best[k]); got = None
        for kind, pr in parse(r.stdout):
            if not check(k, pr): continue
            with lock:
                if len(pr) < len(best[k]):
                    print('IMPROVED', k, len(best[k]), '->', len(pr), 'src', src, 'cfg', cfg, flush=True)
                    best[k] = pr; improved[k] = pr; arch[k] = []; hot.add(k); got = len(pr)
                elif len(pr) == len(best[k]) and pr != best[k] and pr not in arch[k]:
                    arch[k] = (arch[k] + [pr])[-20:]; got = got or len(pr)
        with lock: stats.append((round(time.time() - T0), k, src, cfg, round(time.time() - t1, 1), n0, got if got else n0))
NPROC = len(os.sched_getaffinity(0)) or 4
print('nproc', NPROC, flush=True)
def save():
    with lock:
        snap = {k: list(v) for k, v in best.items()}; imp = dict(improved); st = list(stats); va = {k: list(arch[k]) for k in mine}
    for k in imp: assert check(k, snap[k]), k
    ids = sorted(P)
    pd.DataFrame({'id': ids, 'program': [json.dumps(snap[k], separators=(',', ':')) for k in ids]}).to_csv(os.path.join(OUT, 'submission.csv'), index=False)
    pd.DataFrame({'id': sorted(imp), 'program': [json.dumps(imp[k], separators=(',', ':')) for k in sorted(imp)]}).to_csv(os.path.join(OUT, f'plan16_improved_shard{SHARD}.csv'), index=False)
    with open(os.path.join(OUT, f'plan16_variants_shard{SHARD}.jsonl'), 'w') as f:
        for k in mine:
            for pr in va[k]: f.write(json.dumps({'k': k, 'p': pr}, separators=(',', ':')) + '\n')
    pd.DataFrame(st, columns=['t', 'id', 'src', 'cfg', 'secs', 'len_in', 'len_out']).to_csv(os.path.join(OUT, f'plan16_stats_shard{SHARD}.csv'), index=False)
    tot = sum(len(v) for v in snap.values()); cpu_h = sum(s[4] for s in st) / 3600
    print(f'SAVE t={time.time()-T0:.0f}s runs {len(st)} cpu-hours {cpu_h:.1f} improved {len(imp)} BEFORE {BASE_TOTAL} AFTER {tot} GAIN {BASE_TOTAL - tot}', flush=True)
def saver():
    while time.time() - T0 < TOTAL_SEC:
        time.sleep(1800); save()
threading.Thread(target=saver, daemon=True).start()
with ThreadPoolExecutor(NPROC) as ex: list(ex.map(worker, range(NPROC)))

save()
print('PLAN 16 SHARD', SHARD, 'done')
