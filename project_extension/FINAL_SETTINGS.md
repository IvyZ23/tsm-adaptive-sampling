# Final adaptive settings (frozen)

Frozen on 2026-12-01, **before** running anything on the report set. These
settings must not be changed after seeing report-set results; if they are,
say so in the report.

## How they were chosen

- **Tuning set:** Person B's and Person C's clips (12 clips, 72 gestures).
- **Report set (held out):** Person A's clips, including `busy` (36 gestures plus
  15 s of non-gesture movement). Not used for any choice below.
- **Sweep:** 24 settings, every combination of threshold 1 / 1.5 / 2 / 3,
  active stride 1 / 2, idle stride 4 / 6 / 8, and hold 1 s.
- **Rule** (compared with stride 2, the original demo):
  1. detects at most 1 fewer gesture than stride 2;
  2. median latency at most 0.2 s slower;
  3. no fixed stride is at least as good on detection, latency and false
     gestures while running the model on no more frames.

  The pick is the setting that passes with the fewest model runs.
- **Results:** 10 of 24 settings passed. Full table in
  `results_sweep/ranking.txt`, which is not in the repo; `sweep.py` writes it
  (see "Reproduce the sweep" in [README.md](README.md)). Figure in
  `figures/pick_results_sweep.png`.

## The three settings

| Setting | Why it's included | Share of frames the model ran on | Detected (of 72) | Median latency | False gestures per min |
|---|---|---|---|---|---|
| `adaptive_t3_a2_i8_h1` | The rule's pick: cheapest setting that passes | 23% | 66 | 0.50 s | 3.46 |
| `adaptive_t1.5_a2_i8_h1` | Matches stride 2's detection with about half the model runs | 28% | 67 | 0.37 s | 3.46 |
| `adaptive_t1.5_a2_i6_h1` | Most accurate setting that passes | 31% | 68 | 0.40 s | 2.77 |

Tuning-set results for comparison:

| Fixed stride | Share of frames the model ran on | Detected (of 72) | Median latency | False gestures per min |
|---|---|---|---|---|
| stride 1 | 100% | 64 | 0.33 s | 0.92 |
| stride 2 (original demo) | 50% | 67 | 0.40 s | 2.31 |
| stride 4 | 25% | 69 | 0.53 s | 4.85 |

**How to read a setting name.** `t` is the motion threshold, `a` the active
stride, `i` the idle stride and `h` the hold in seconds. For example,
`adaptive_t3_a2_i8_h1` runs the model on every 2nd frame while there is motion
(score of at least 3) and on every 8th frame once the scene has been still for 1 s.

## Compared against

`fixed_stride1`, `fixed_stride2` (original demo) and `fixed_stride4`, the
strongest fixed-stride rival on the tuning set.

## Next run (report set: accuracy and timing together)

```bash
cd code
python timing.py --adaptive adaptive_t3_a2_i8_h1 adaptive_t1.5_a2_i8_h1 adaptive_t1.5_a2_i6_h1 --strides 1 2 4
```
