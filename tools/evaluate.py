"""Test the trained model from the command line, without the web page.

    python tools/evaluate.py              # 3 tests, 40 random nets each
    python tools/evaluate.py --trials 200 --threshold 0.5

1. The training scene (what the notebook reported).
2. The clean Samson scene with no nets (false alarms only).
3. Random nets hidden at new spots, split by what is underneath (tree / soil / water).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import pipeline  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=40, help="random nets per background")
ap.add_argument("--size", type=int, default=8)
ap.add_argument("--strength", type=float, default=0.8)
ap.add_argument("--threshold", type=float, default=0.6)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()


def line(name, m):
    found = "   -  " if m["found"] is None else f"{m['found'] * 100:5.1f}%"
    print(f"  {name:34s} found {found}   false alarms {m['false_alarms'] * 100:5.2f}%")


print(f"\nModel: {pipeline.NET_MODEL.layers}  ({pipeline.NET_MODEL.params:,} params), threshold {a.threshold:.0%}\n")

r = pipeline.analyze("training", [], a.threshold)
line("Training scene (2 nets)", r["metrics"])
r = pipeline.analyze("clean", [], a.threshold)
line("Clean Samson (no nets)", r["metrics"])

print(f"\n  New spots, {a.size}x{a.size} nets at {a.strength:.0%} strength, {a.trials} trials each:")
rng = np.random.default_rng(a.seed)
for bg in ["Tree", "Soil", "Water"]:
    found, fa = [], []
    for _ in range(a.trials):
        nets = pipeline.random_nets(1, a.size, a.strength, bg, int(rng.integers(1 << 31)))
        if not nets:
            continue
        m = pipeline.analyze("clean", nets, a.threshold)["metrics"]
        found.append(m["found"])
        fa.append(m["false_alarms"])
    line(f"  net on {bg.lower()}", {"found": float(np.mean(found)), "false_alarms": float(np.mean(fa))})
print()
