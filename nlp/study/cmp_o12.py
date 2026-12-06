"""Compare 12x768 OpenWebText runs with the LayerNorm reference (lr 6e-4, 3 seeds).

Usage: python nlp/study/cmp_o12.py [log-name globs...]   (default: p12-*)
"""
import glob
import os
import re
import statistics as st
import sys

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
LN = ["o12-ln-lr6e-4", "o12-ln-lr6e-4-s1", "o12-ln-lr6e-4-s2"]
STEPS = (500, 1000, 2000, 3000, 4000, 5000)


def evals(name):
    text = open(os.path.join(LOGS, name + ".out")).read()
    return [(int(s), float(t), float(v)) for s, t, v in
            re.findall(r"^step (\d+): train loss ([\d.]+), val loss ([\d.]+)", text, re.M)]


def summary(name):
    e = evals(name)
    return {"evals": e, "mean": st.mean(t for s, t, v in e if s >= 250) if e else float("nan"),
            "train": e[-1][1] if e else float("nan"), "val": e[-1][2] if e else float("nan"),
            "last": e[-1][0] if e else 0}


ref = [summary(n) for n in LN]
ref_mean = st.mean(r["mean"] for r in ref)
ref_train = st.mean(r["train"] for r in ref)
ref_val = st.mean(r["val"] for r in ref)
ref_at = {s: st.mean(dict((x, t) for x, t, v in r["evals"])[s] for r in ref) for s in STEPS}
print(f"LayerNorm (3 seeds): mean {ref_mean:.4f}  final train {ref_train:.4f}  val {ref_val:.4f}  "
      f"(seed range val {min(r['val'] for r in ref):.4f}-{max(r['val'] for r in ref):.4f})")
print(f"{'run':18s} {'step':>5s} {'mean%':>7s} {'dtrain':>7s} {'dval':>7s}  train-loss gap at " + " ".join(map(str, STEPS)))
names = sorted({os.path.basename(f)[:-4] for g in (sys.argv[1:] or ["p12-*"])
                for f in glob.glob(os.path.join(LOGS, g + ".out"))})
for n in ["o12-bwB-lr6e-4"] + names:
    r = summary(n)
    at = dict((s, t) for s, t, v in r["evals"])
    gaps = " ".join(f"{at[s] - ref_at[s]:+.3f}" if s in at else "   -  " for s in STEPS)
    done = r["last"] == 5000
    print(f"{n:18s} {r['last']:5d} {100 * (r['mean'] / ref_mean - 1):+6.2f}% "
          f"{(r['train'] - ref_train) if done else float('nan'):+.4f} {(r['val'] - ref_val) if done else float('nan'):+.4f}  {gaps}")
