"""Test-Metriken mehrerer Runs zusammenfassen: Mittelwert ± Standardabweichung über Seeds.

Runs mit identischer Config (bis auf den Seed) werden zu einer Gruppe zusammengefasst.
Angezeigt werden nur die Config-Parameter, in denen sich die Gruppen unterscheiden.

Aufruf (aus dem Repo-Root):
    python scripts/summarize_runs.py                       # alle Runs in runs/
    python scripts/summarize_runs.py runs/2026-12-14_*     # nur bestimmte Runs
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ["val_nrmse_uv", "val_nrmse_u", "val_nrmse_v", "val_nrmse_p", "val_l2_mean"]

run_dirs = [Path(p) for p in sys.argv[1:]] or sorted(Path("runs").iterdir())

# 1. Runs einlesen, nach Config ohne Seed gruppieren
groups = defaultdict(list)  # config_key -> [(seed, metrics, run_name)]
configs = {}
for run in run_dirs:
    cfg_file, test_file = run / "config.json", run / "test_metrics.json"
    if not (cfg_file.exists() and test_file.exists()):
        continue  # abgebrochen oder noch am Laufen
    cfg = json.loads(cfg_file.read_text())
    seed = cfg.pop("seed", None)
    key = json.dumps(cfg, sort_keys=True)
    configs[key] = cfg
    groups[key].append((seed, json.loads(test_file.read_text())["test_metrics"], run.name))

if not groups:
    sys.exit("Keine fertigen Runs (config.json + test_metrics.json) gefunden.")

# 2. Nur die Parameter anzeigen, die sich zwischen den Gruppen unterscheiden
all_keys = sorted(set().union(*(c.keys() for c in configs.values())))
varying = [k for k in all_keys if len({json.dumps(c.get(k)) for c in configs.values()}) > 1]

# 3. Ausgabe
for key, runs in groups.items():
    cfg = configs[key]
    label = ", ".join(f"{k}={cfg.get(k)}" for k in varying) or "(einzige Config)"
    seeds = sorted(str(s) for s, _, _ in runs)
    print(f"\n{label}")
    print(f"  n={len(runs)}  Seeds: {', '.join(seeds)}")
    for m in METRICS:
        vals = np.array([r[m] for _, r, _ in runs if m in r])
        if len(vals) == 0:
            continue
        if len(vals) > 1:
            std = f"{vals.std(ddof=1):6.2%}"  # Stichproben-Std
            spread = f"   (min {vals.min():.2%}, max {vals.max():.2%})"
        else:
            std, spread = "     -", ""
        print(f"  {m:14s} {vals.mean():7.2%} +/- {std}{spread}")
