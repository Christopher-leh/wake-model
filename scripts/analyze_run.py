"""Diagnose eines Runs: Wo und warum liegt das PINN daneben? (siehe plan.md, Punkt 1)

- Fehler von u und v getrennt nach Einflussmaske (Alter der Lidar-Information),
  gegen das rohe UND das gaußgefilterte Feld
- Hovmöller-Plots (x-t) von u: Wahrheit, Vorhersage, Fehler
- Druckrampe und Ebenenmittel von u über x

Aufruf (aus dem Repo-Root, läuft auch auf der CPU):
    python scripts/analyze_run.py runs/<run_dir>              # best_model.pt
    python scripts/analyze_run.py runs/<run_dir> model.pt

Ergebnisse landen in runs/<run_dir>/analysis_<checkpoint>/.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # nur speichern, kein Fenster
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import L_REF, U_REF, WakeData2Dtime, sampling_from_config
from src.models import Pinn2D

U_ADV = 9.6  # Advektionsgeschwindigkeit [m/s], aus den LES-Daten bestimmt
R_INFO = 40.0  # so weit [m] gilt eine Messung auch für ihre Umgebung
AGE_FRESH = 30.0  # [s], danach ist die Korrelation entlang der Strömung < 0,6
SIGMA_M = 20.0  # Gaußfilter [m], gleicher Wert wie in data.py
X_LAST = 15883.0  # letzte Turbinenspalte [m]
BANDS = {"y 250-380 m": (250.0, 380.0), "y < 600 m": (0.0, 600.0)}


def load_run(run_dir: Path, ckpt_name: str, device: str):
    """Daten und Modell wie in train.py aufbauen (gleicher Seed -> gleiche Trainingspunkte)."""
    config = json.loads((run_dir / "config.json").read_text())
    assert config["dataset"] == "wake_2dtime", "Nur wake_2dtime unterstützt"

    data = WakeData2Dtime(
        data_dir="data",
        device=device,
        rng=np.random.default_rng(config["seed"]),
        sampling=sampling_from_config(config),
        beams_per_snapshot=config.get("beams_per_snapshot", 2),
        **{
            k: config[k]
            for k in (
                "z_index", "n_train", "n_col", "cone_angle", "radius",
                "gauss_filter", "interpolation", "rotor_col_frac",
            )
        },
    )
    model = Pinn2D(
        in_dim=3,
        out_dim=3,
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
    ).to(device)
    ckpt = torch.load(run_dir / ckpt_name, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return data, model, ckpt["epoch"]


def predict(model, data, device: str) -> dict:
    """u, v, p auf dem ganzen Gitter, Form (n_x, n_y, n_t), entdimensionalisiert."""
    coords = np.column_stack([data.X.ravel(), data.Y.ravel(), data.T.ravel()])
    coords = torch.tensor(coords, dtype=torch.float32)
    with torch.no_grad():
        out = torch.cat([model(c.to(device)).cpu() for c in coords.split(100_000)])
    return {n: out[:, i].numpy().reshape(data.X.shape) for i, n in enumerate("uvp")}


def information_age(points: np.ndarray, x, y, t) -> np.ndarray:
    """Alter der jüngsten Messung, die einen Gitterpunkt erreicht; inf = nie erreicht.

    points: (N, 3) Messpunkte [x, y, t] in m und s. Annahme: Strukturen schwimmen
    unverändert mit U_ADV mit. Eine Messung bei t_m legt deshalb auch fest, was
    früher weiter stromauf war -> Alter = |t - t_m|, vorwärts und rückwärts.
    """
    dx, dy = x[1] - x[0], y[1] - y[0]
    age = np.full((len(x), len(y), len(t)), np.inf)
    nx, ny = int(R_INFO / dx) + 1, int(R_INFO / dy) + 1
    for k, tk in enumerate(t):
        x_now = points[:, 0] + U_ADV * (tk - points[:, 2])
        a = np.abs(tk - points[:, 2])
        ix = np.rint((x_now - x[0]) / dx).astype(int)
        iy = np.rint((points[:, 1] - y[0]) / dy).astype(int)
        for ox in range(-nx, nx + 1):
            for oy in range(-ny, ny + 1):
                i, j = ix + ox, iy + oy
                ok = (i >= 0) & (i < len(x)) & (j >= 0) & (j < len(y))
                i, j = i[ok], j[ok]
                near = np.hypot(x[i] - x_now[ok], y[j] - points[ok, 1]) <= R_INFO
                # minimum.at statt age[...] = : mehrere Messungen können dieselbe Zelle treffen
                np.minimum.at(age[:, :, k], (i[near], j[near]), a[ok][near])
    return age


def errors(pred: np.ndarray, true: np.ndarray, value_range: float) -> dict:
    """Fehlermaße auf einer Auswahl von Punkten. value_range kommt vom ganzen Feld,
    damit der NRMSE zwischen den Auswahlen vergleichbar bleibt."""
    if pred.size == 0:
        return {"rmse_ms": None, "l2": None, "nrmse": None}
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    return {
        "rmse_ms": rmse * U_REF,
        "l2": rmse / float(np.sqrt(np.mean(true**2))),
        "nrmse": rmse / value_range,
    }


def error_table(pred: dict, refs: dict, age: np.ndarray, x, test_t) -> dict:
    """Fehler auf den Test-Zeitschritten, getrennt nach Alter der Information."""
    age = age[:, :, test_t]
    behind = np.broadcast_to((x > X_LAST)[:, None, None], age.shape)
    classes = {
        "gesamt": np.ones(age.shape, bool),
        f"Alter <= {AGE_FRESH:.0f} s": age <= AGE_FRESH,
        f"Alter > {AGE_FRESH:.0f} s": (age > AGE_FRESH) & np.isfinite(age),
        "nie erreicht": np.isinf(age),
        "hinter letzter Spalte": behind,
    }
    table = {}
    for name, mask in classes.items():
        row = {"anteil": float(mask.mean())}
        for ref_name, ref in refs.items():
            for var in "uv":
                true = ref[var][:, :, test_t]
                row[f"{var}_{ref_name}"] = errors(
                    pred[var][:, :, test_t][mask], true[mask], float(np.ptp(true))
                )
        table[name] = row
    return table


def print_table(table: dict) -> None:
    cols = ["u_roh", "u_gefiltert", "v_roh", "v_gefiltert"]
    print(f"\n{'Rel. L2 (NRMSE)':24s}{'Anteil':>8s}" + "".join(f"{c:>18s}" for c in cols))
    for name, row in table.items():
        cells = [
            "-" if row[c]["l2"] is None else f"{row[c]['l2']:.1%} ({row[c]['nrmse']:.1%})"
            for c in cols
        ]
        print(f"{name:24s}{row['anteil']:8.1%}" + "".join(f"{c:>18s}" for c in cells))


def plot_hovmoeller(pred_u, true_u, age, x, y, t, save_path: Path) -> None:
    """x-t-Diagramme pro y-Band. Mitschwimmende Strukturen erscheinen als Diagonalen."""
    fig, axes = plt.subplots(
        len(BANDS), 4, figsize=(21, 4.2 * len(BANDS)), constrained_layout=True, squeeze=False
    )
    for row, (label, (lo, hi)) in zip(axes, BANDS.items()):
        band = (y >= lo) & (y < hi)
        u_t = true_u[:, band].mean(axis=1) * U_REF
        u_p = pred_u[:, band].mean(axis=1) * U_REF
        # erst Betrag, dann Mittel: sonst heben sich Fehler innerhalb des Bandes auf
        err = np.abs(pred_u - true_u)[:, band].mean(axis=1) * U_REF
        reached = (age[:, band] <= AGE_FRESH).mean(axis=1)

        vmin, vmax = u_t.min(), u_t.max()
        panels = [
            (u_t, "viridis", vmin, vmax, "u Wahrheit (gefiltert) [m/s]"),
            (u_p, "viridis", vmin, vmax, "u PINN [m/s]"),
            (err, "inferno", 0, None, "|Fehler| [m/s]"),
            (reached, "Blues", 0, 1, f"Anteil mit Information <= {AGE_FRESH:.0f} s"),
        ]
        for ax, (f, cmap, lo_c, hi_c, title) in zip(row, panels):
            im = ax.pcolormesh(x, t, f.T, cmap=cmap, vmin=lo_c, vmax=hi_c, shading="nearest")
            fig.colorbar(im, ax=ax)
            ax.axvline(X_LAST, color="red", ls=":", lw=1.2)
            ax.set(title=f"{title}, {label}", xlabel="x [m]", ylabel="t [s]")
    fig.suptitle("Rot gepunktet: letzte Turbinenspalte")
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def profiles(field: dict) -> tuple[np.ndarray, np.ndarray]:
    """Ebenenmittel über y und t: u(x) und p(x), p ohne Mittelwert."""
    u, p = field["u"].mean(axis=(1, 2)), field["p"].mean(axis=(1, 2))
    return u, p - p.mean()


def plot_profiles(pred: dict, true: dict, x, save_path: Path) -> dict:
    """Balanciert das Netz den Rotorschub über Druck (p fällt) statt über Bremsen (u fällt)?"""
    fig, (ax_u, ax_p) = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
    result = {}
    for name, field, style in (("Wahrheit", true, "k-"), ("PINN", pred, "C1-")):
        u, p = profiles(field)
        slope = float(np.polyfit(x / L_REF, p, 1)[0])
        upstream, downstream = x < 12000, x > 15000  # vor der ersten / ab der vierten Spalte
        drop = float((u[upstream].mean() - u[downstream].mean()) * U_REF)
        result[name] = {"p_steigung_pro_D": slope, "u_abnahme_ms": drop}
        ax_u.plot(x, u * U_REF, style, label=f"{name} (Abnahme {drop:.2f} m/s)")
        ax_p.plot(x, p, style, label=f"{name} (Steigung {slope:.1e} pro D)")
    ax_u.set(title="Ebenenmittel von u", xlabel="x [m]", ylabel="u [m/s]")
    ax_p.set(title="Ebenenmittel von p", xlabel="x [m]", ylabel="p / U_ref² [-]")
    for ax in (ax_u, ax_p):
        ax.grid(alpha=0.4)
        ax.legend()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return result


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run_dir = Path(sys.argv[1])
    ckpt_name = sys.argv[2] if len(sys.argv) > 2 else "best_model.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data, model, epoch = load_run(run_dir, ckpt_name, device)
    pred = predict(model, data, device)
    x, y, t = data.X_phys[:, 0, 0], data.Y_phys[0, :, 0], data.T_phys[0, 0, :]

    raw = data.true_dict  # Auswertungsfelder sind immer ungefiltert
    sigma = (SIGMA_M / np.diff(x).mean(), SIGMA_M / np.diff(y).mean(), 0)
    smooth = {n: ndimage.gaussian_filter(f, sigma) for n, f in raw.items()}

    # Trainingspunkte von [-1, 1] zurück in m und s
    lo = np.array([x[0], y[0], t[0]])
    hi = np.array([x[-1], y[-1], t[-1]])
    points = lo + (data.coords_data.cpu().numpy() + 1) / 2 * (hi - lo)
    age = information_age(points, x, y, t)

    out_dir = run_dir / f"analysis_{Path(ckpt_name).stem}"
    out_dir.mkdir(exist_ok=True)
    print(f"{run_dir.name}, {ckpt_name}, Epoche {epoch}")
    table = error_table(pred, {"roh": raw, "gefiltert": smooth}, age, x, data.test_t)
    print_table(table)

    plot_hovmoeller(pred["u"], smooth["u"], age, x, y, t, out_dir / "hovmoeller_u.png")
    prof = plot_profiles(pred, smooth, x, out_dir / "profile_u_p.png")
    print()
    for name, r in prof.items():
        print(f"{name:9s} p-Steigung {r['p_steigung_pro_D']:+.2e} pro D | "
              f"u-Abnahme {r['u_abnahme_ms']:.2f} m/s")

    (out_dir / "analysis.json").write_text(
        json.dumps({"epoch": epoch, "fehler": table, "profile": prof}, indent=2, ensure_ascii=False)
    )
    print(f"\nGespeichert in {out_dir}/")


if __name__ == "__main__":
    main()
