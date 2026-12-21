"""Plots + Test-Metriken für ein beliebiges Checkpoint eines Runs neu erzeugen.

Aufruf (aus dem Repo-Root):
    python scripts/plot_run.py runs/<run_dir>              # letztes Modell (model.pt)
    python scripts/plot_run.py runs/<run_dir> best_model.pt
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import WakeData2Dtime, sampling_from_config
from src.models import Pinn2D
from src.problems import NS2DtimePINN
from src.visualizer import plot_time_slices

run_dir = Path(sys.argv[1])
ckpt_name = sys.argv[2] if len(sys.argv) > 2 else "model.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

config = json.loads((run_dir / "config.json").read_text())
assert config["dataset"] == "wake_2dtime", "Nur wake_2dtime unterstützt"

# Gleiche Seeds + gleiche Reihenfolge wie in train.py -> gleiche Splits
rng = np.random.default_rng(config["seed"])
torch.manual_seed(config["seed"])

data = WakeData2Dtime(
    data_dir="data",
    z_index=config["z_index"],
    n_train=config["n_train"],
    n_col=config["n_col"],
    device=device,
    rng=rng,
    cone_angle=config["cone_angle"],
    radius=config["radius"],
    sampling=sampling_from_config(config),
    beams_per_snapshot=config.get("beams_per_snapshot", 2),
    gauss_filter=config["gauss_filter"],
    interpolation=config["interpolation"],
    rotor_col_frac=config["rotor_col_frac"],
)
model = Pinn2D(
    in_dim=3, out_dim=3, hidden_dim=config["hidden_dim"], num_layers=config["num_layers"]
).to(device)
problem = NS2DtimePINN(
    model=model,
    nu=config["nu"],
    data_weight=config["data_weight"],
    pde_weight_imp=config["pde_weight_imp"],
    pde_weight_cont=config["pde_weight_cont"],
    scales=data.scales,
)

ckpt = torch.load(run_dir / ckpt_name, map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

tag = Path(ckpt_name).stem
test_metrics = problem.evaluate(data.test_batch)
print(f"TEST ({ckpt_name}, Epoch {ckpt['epoch']}):")
for kind in ["nrmse", "l2"]:
    print(f"  {kind:5s} " + "  ".join(f"{n} {test_metrics[f'val_{kind}_{n}']:.2%}" for n in "uvp"))
(run_dir / f"test_metrics_{tag}.json").write_text(
    json.dumps({"test_metrics": test_metrics, "epoch": ckpt["epoch"]}, indent=2)
)

plot_time_slices(
    model,
    data,
    [data.train_t[0], data.val_t[2], data.test_t[4]],
    device=device,
    save_prefix=run_dir / f"pinn_eval_{tag}",
)
print(f"Plots gespeichert unter {run_dir}/pinn_eval_{tag}_*.png")
