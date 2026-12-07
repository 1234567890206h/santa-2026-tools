# Santa 2026 Tools

![Santa 2026 Tools](cover.png)

Open tools I built for the Kaggle competition [Santa 2026 - The Elf Calculator](https://www.kaggle.com/competitions/santa-2026): write arithmetic programs (+ - * /, 48 registers, positive exact integers below a value limit) that produce every target number in as few instructions as possible.

## Files

| File | What it does |
|---|---|
| `merge_best.py` | Reads every submission CSV attached to a notebook, validates each program with an exact referee (same rules as the competition), and keeps the shortest valid program per puzzle. |
| `hidden_bases.py` | Detects hidden bases: many targets have the form T = q*B + r. Uses continued fractions and GCDs to find B, then reports puzzles where a detected base (or k*B, k <= 16) never appears as a value in the best known program. |
| `triwalk_runner.py` | A sharded driver for the triwalk engine by goodpjw2008 (Apache-2.0, used unchanged). Splits puzzles across sessions, prioritises by length, reuses equal-length variants, validates every result and saves a checkpoint every 30 minutes. |

## Results (honest)

- Hidden bases: on the best public programs (Dec 2026), bases were found in 656 puzzles, and in 516 of them at least one base is absent from the program. These are candidates for a targeted search that builds B first.
- Triwalk runner: about 132 CPU-hours over the public frontier produced 0 improvements. The frontier looks locally saturated for this kind of walk. Negative results are still results.

## Kaggle notebooks

- [Hidden Bases Missing in 518 Puzzles](https://www.kaggle.com/code/mohammedhasanabdulla/santa-2026-hidden-bases-missing-in-518-puzzles)
- [Triwalk Runner: Shards + Checkpoints](https://www.kaggle.com/code/mohammedhasanabdulla/santa-2026-triwalk-runner-shards-checkpoints)
- [Discussion post](https://www.kaggle.com/competitions/santa-2026/discussion/765772)

## Usage

The scripts are written as Kaggle notebook cells: attach the competition data (and any submission CSVs) as inputs and run. `triwalk_runner.py` also needs `triwalk.cpp` from the dataset `goodpjw2008/santa-2026-dag-lns-programs`; set `P16_SHARD`, `P16_NSHARD` and `P16_TOTAL_SEC` as environment variables.

## License

Apache-2.0 (see LICENSE). The triwalk engine belongs to its author and is not included here.
