import numpy as np
import torch
import h5py
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset, BatchSampler, RandomSampler
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator


def normalize_data(values: np.array) -> np.array:
    """
    scale to [-1, 1]
    """
    values_min = values.min()
    values_max = values.max()
    values_norm = 2.0 * (values - values_min) / (values_max - values_min) - 1.0

    return values_norm, values_min, values_max


def sampling_from_config(config: dict) -> str:
    """Alte Runs haben nur sampling_near_turbine (True/False) statt sampling."""
    if "sampling" in config:
        return config["sampling"]
    return "cone" if config["sampling_near_turbine"] else "random"


def lidar_beam_points(centers_m, t_idx, n_beams=13, opening_deg=42.0, r_min=30.0, r_max=540.0, dr=30.0, beams_per_snapshot=2
):
    """Messpunkte eines scannenden Lidars vor jeder Turbine (Blick stromauf, -x).

    centers_m: (n_turb, 2) Turbinenzentren als (y, x) in Metern.
    t_idx: Snapshot-Indizes, zu denen gemessen wird.
    Pro Snapshot k misst jedes Lidar beams_per_snapshot Strahlen, der Scan läuft
    über theta[(beams_per_snapshot * k + j) % n_beams]. Messpunkte von r_min bis r_max
    im Abstand dr.
    Rückgabe: (N, 3) mit Spalten x [m], y [m], k (Snapshot-Index, als float).
    """
    theta = np.deg2rad(np.linspace(-opening_deg / 2, opening_deg / 2, n_beams))
    r = np.arange(r_min, r_max + dr / 2, dr)
    samples = []
    for k in t_idx:
        for j in range(beams_per_snapshot):
            theta_k = theta[(beams_per_snapshot * k + j) % n_beams]
            for center in centers_m:
                y_c, x_c = center  # in Metern
                for r_i in r:
                    x_lidar = x_c - r_i * np.cos(theta_k)
                    y_lidar = y_c + r_i * np.sin(theta_k)
                    samples.append([x_lidar, y_lidar, k])
    return np.array(samples)


class BasePINNData:
    """Dimensionsunabhängige Basisklasse für Daten.

    Unterklassen setzen in _load_data per _build_tensors die Trainingstensoren
    und zusätzlich self.val_batch / self.test_batch (per _make_batch).
    """

    def __init__(
        self, device: str = "cpu", rng: np.random.Generator | None = None
    ) -> None:
        self.device = device
        self.scales: tuple[float, ...] = ()
        self.rng = rng or np.random.default_rng()

    def _to_tensor(self, a: np.ndarray) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32, device=self.device)

    def _build_tensors(
        self,
        coords_col: np.ndarray,  # (N_col, D_in)    z.B. [x, y] oder [x, y, t]
        coords_data: np.ndarray,  # (N_data, D_in)
        targets_data: np.ndarray,  # (N_data, D_obs)  z.B. [u, v]
        pde_terms: np.ndarray | None = None,  # (N_col, D_pde) z.B. [f_x, f_y, visc]
    ) -> None:
        self.coords_col = self._to_tensor(coords_col)
        if pde_terms is not None:
            self.pde_terms = self._to_tensor(pde_terms)
        else:
            # Platzhalter, damit der Loader immer (coords, pde_terms) liefert
            self.pde_terms = torch.zeros(len(coords_col), 0, device=self.device)
        self.coords_data = self._to_tensor(coords_data)
        self.targets_data = self._to_tensor(targets_data)

    def _make_batch(
        self, coords: np.ndarray, targets: np.ndarray, grid_shape: tuple[int, ...]
    ) -> dict:
        """Auswertungs-Batch (Validierung/Test) für problem.evaluate.
        grid_shape: Form des Gitters, z.B. (n_x, n_y) oder (n_x, n_y, n_t)."""
        return {
            "coords": self._to_tensor(coords),
            "targets": self._to_tensor(targets),
            "grid_shape": grid_shape,
        }

    def get_loaders(
        self, batch_size_col: int = 500, batch_size_data: int | None = None
    ) -> tuple[DataLoader, DataLoader]:
        # BatchSampler holt ganze Batches auf einmal per Index -> viel schneller
        # als einzelne Samples, da alle Tensoren schon auf dem Device liegen
        col_dataset = TensorDataset(self.coords_col, self.pde_terms)
        col_loader = DataLoader(
            col_dataset,
            sampler=BatchSampler(
                RandomSampler(col_dataset), batch_size_col, drop_last=False
            ),
            batch_size=None,
        )

        data_dataset = TensorDataset(self.coords_data, self.targets_data)
        bs_data = batch_size_data or len(data_dataset)
        data_loader = DataLoader(
            data_dataset,
            sampler=BatchSampler(RandomSampler(data_dataset), bs_data, drop_last=False),
            batch_size=None,
        )

        return col_loader, data_loader


class WakeData2D(BasePINNData):
    """Zeitlich gemitteltes Feld (Mean Flow), eine z-Ebene. Koordinaten [x, y]."""

    def __init__(
        self,
        data_dir: str,
        z_index: int,
        n_train: int,
        n_col: int,
        device: str = "cpu",
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__(device=device, rng=rng)
        self.data_dir = Path(data_dir)
        self.z_index = z_index
        self.n_train = n_train
        self.n_col = n_col

        self._load_data()

    def _load_data(self) -> None:
        with h5py.File(self.data_dir / "meanvelocity.h5", "r") as data_file:
            field = np.asarray(
                data_file["meanvelocity_0001"]
            )  # z,y,x, (u, v, w) (25, 30, 301, 3)
            x = np.asarray(data_file["xcoor"], dtype=np.float32)
            y = np.asarray(data_file["ycoor"], dtype=np.float32)

        with h5py.File(self.data_dir / "meanpressure.h5", "r") as data_file:
            pressure = np.asarray(data_file["meanpressure_0001"])  # z,y,x (25, 30, 301)

        x_norm, x_min, x_max = normalize_data(x)
        y_norm, y_min, y_max = normalize_data(y)

        x_scale = float(2.0 / (x_max - x_min))
        y_scale = float(2.0 / (y_max - y_min))
        self.scales = (x_scale, y_scale)

        self.X, self.Y = np.meshgrid(x_norm, y_norm, indexing="ij")  # X, Y (301, 30)

        self.X_phys, self.Y_phys = np.meshgrid(
            x, y, indexing="ij"
        )  # zum plotten der physikalischen Lösung

        # without transpose it would be (y, x)
        u_true = field[self.z_index, :, :, 0].T  # u (301, 30)
        v_true = field[self.z_index, :, :, 1].T  # v (301, 30)
        p_true = np.squeeze(pressure[self.z_index]).T  # p (301, 30)
        self.true_dict = {"u": u_true, "v": v_true, "p": p_true}

        x_data = self.rng.integers(0, len(x), size=self.n_train)
        y_data = self.rng.integers(0, len(y), size=self.n_train)

        x_col = self.rng.integers(0, len(x), size=self.n_col)
        y_col = self.rng.integers(0, len(y), size=self.n_col)

        self._build_tensors(
            coords_col=np.column_stack([x_norm[x_col], y_norm[y_col]]),
            coords_data=np.column_stack([x_norm[x_data], y_norm[y_data]]),
            targets_data=np.column_stack(
                [u_true[x_data, y_data], v_true[x_data, y_data]]
            ),
        )

        # Mean Flow: keine Zeit zum Zurückhalten -> Validierung = Test = ganzes Gitter
        full_grid = self._make_batch(
            coords=np.column_stack([self.X.ravel(), self.Y.ravel()]),
            targets=np.column_stack([u_true.ravel(), v_true.ravel(), p_true.ravel()]),
            grid_shape=self.X.shape,
        )
        self.val_batch = full_grid
        self.test_batch = full_grid


# Referenzgrößen (für entdimensionalisierung)
L_REF = 126.0  # (Referenzlänge, hier Rotordurchmesser)
U_REF = 10.0  # (Referenzgeschwindigkeit, hier Windgeschwindigkeit vor der Turbine)
T_REF = L_REF / U_REF  # (Referenzzeit)


# [x,y,t], [u,v,p]
class WakeData2Dtime(BasePINNData):
    def __init__(
        self,
        data_dir: str,
        z_index: int,
        n_train: int,
        n_col: int,
        device: str = "cpu",
        rng: np.random.Generator | None = None,
        gauss_filter: bool = False,
        cone_angle: float = np.pi / 8,  # Beispiel: 45 Grad Kegelwinkel
        radius: float = 50,  # Beispiel: Radius des Kegels (920 m in x und etwa 985 m in y.)
        sampling: str = "cone",          # "cone" | "beams" | "random"
        beams_per_snapshot: int = 2,
        interpolation: bool = True,  # Wenn True, werden die Datenpunkte für die Trainingsdaten interpoliert, sonst werden sie direkt aus den Daten genommen
        rotor_col_frac: float = 0.2,
        vertical_terms: bool = False,  # Wenn True, kommt ∂w/∂z aus den Ebenen darüber und darunter in die Kontinuität (Orakel aus der LES)
        vertical_momentum: bool = False,  # Wenn True, kommen w·∂u/∂z und w·∂v/∂z in die Impulsgleichungen (Orakel aus der LES)
    ) -> None:
        super().__init__(device=device, rng=rng)
        self.data_dir = Path(data_dir)
        self.z_index = z_index
        self.n_train = n_train
        self.n_col = n_col
        self.dt = 0.5
        self.cone_angle = cone_angle
        self.radius = radius
        self.sampling_near_turbine = sampling
        self.beams_per_snapshot = beams_per_snapshot
        self.gauss_filter = gauss_filter
        self.interpolation = interpolation
        self.rotor_col_frac = rotor_col_frac
        self.vertical_terms = vertical_terms
        self.vertical_momentum = vertical_momentum
        if vertical_momentum and not vertical_terms:
            raise ValueError("vertical_momentum braucht vertical_terms=True")

        self._load_data()

    def _load_snapshots(self, prefix: str, z_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Lädt alle <prefix>_t*.h5, gibt (snapshots, field) zurück.
        field-Shape: (n_t, y, x, n_comp) – nur die Ebene z_index."""
        snapshots, fields = [], []
        for path in sorted(self.data_dir.glob(f"{prefix}_t*.h5")):
            with h5py.File(path, "r") as f:
                for key in sorted(k for k in f if k.startswith(f"{prefix}_")):
                    snapshots.append(int(key.split("_")[1]))  # velocity_0013 -> 13
                    fields.append(
                        f[key][z_index, :, :, :]
                    )  # nur die Ebene z_index
        return np.array(snapshots), np.stack(fields)

    def _grid_batch(self, t_ids, u, v, p) -> dict:
        """Auswertungs-Batch über das ganze x-y-Gitter, nur für die Zeitschritte t_ids."""
        sl = (slice(None), slice(None), t_ids)
        return self._make_batch(
            coords=np.column_stack(
                [self.X[sl].ravel(), self.Y[sl].ravel(), self.T[sl].ravel()]
            ),
            targets=np.column_stack([u[sl].ravel(), v[sl].ravel(), p[sl].ravel()]),
            grid_shape=(self.X.shape[0], self.X.shape[1], len(t_ids)),
        )

    def _load_data(self) -> None:
        t_snap, vel = self._load_snapshots("velocity", self.z_index)  # vel: (n_t, y, x, 3)
        t_snap_p, pres = self._load_snapshots("pressure", self.z_index)  # pres: (n_t, y, x, 1)
        t_snap_f, force = self._load_snapshots("force", self.z_index)
        t_snap_visc, visc = self._load_snapshots("sgsviscosity", self.z_index)

        with h5py.File(self.data_dir / "velocity_t0001.h5", "r") as data_file:
            x = np.asarray(data_file["xcoor"], dtype=np.float32)
            y = np.asarray(data_file["ycoor"], dtype=np.float32)
            z = np.asarray(data_file["zcoor"], dtype=np.float32)

        if self.vertical_terms:
            # ∂w/∂z per zentraler Differenz aus den Ebenen darüber und darunter
            _, vel_above = self._load_snapshots("velocity", self.z_index + 1)
            _, vel_below = self._load_snapshots("velocity", self.z_index - 1)
            dz = z[self.z_index + 1] - z[self.z_index - 1]  # 10 m bei z_index 17
            w_z = (vel_above[:, :, :, 2] - vel_below[:, :, :, 2]) / dz  # (n_t, y, x)
            if self.vertical_momentum:
                w = vel[:, :, :, 2]  # (n_t, y, x), noch ungefiltert: erst multiplizieren, dann filtern
                w_uz = w * (vel_above[:, :, :, 0] - vel_below[:, :, :, 0]) / dz
                w_vz = w * (vel_above[:, :, :, 1] - vel_below[:, :, :, 1]) / dz

        t = (t_snap - t_snap[0]) * self.dt
        n_t = len(t)
        t_idx = np.arange(n_t)  # Indexe der Zeitschritte, die wir verwenden

        vel_raw, pres_raw = vel.copy(), pres.copy()  # für Vergleich mit den rohen Daten
        if self.gauss_filter:
            # gauß filter um kleine turbulenzen zu glätten
            dx, dy = np.diff(x).mean(), np.diff(y).mean()
            sig_m = 20.0  # gewünschte Glättung in Metern
            sigma = (0, sig_m / dy, sig_m / dx, 0)
            vel = ndimage.gaussian_filter(vel, sigma=sigma)  # nur in x,y glätten
            pres = ndimage.gaussian_filter(pres, sigma=sigma)  # nur in x,y glätten
            visc = ndimage.gaussian_filter(visc, sigma=sigma)  # nur in x,y glätten
            force = ndimage.gaussian_filter(force, sigma=sigma)  # nur in x,y glätten
            if self.vertical_terms:
                # w_z hat keine Komponenten-Achse -> nur die ersten drei sigma-Werte
                w_z = ndimage.gaussian_filter(w_z, sigma=sigma[:3])  # nur in x,y glätten
                if self.vertical_momentum:
                    w_uz = ndimage.gaussian_filter(w_uz, sigma=sigma[:3])
                    w_vz = ndimage.gaussian_filter(w_vz, sigma=sigma[:3])

        # zwischenschritte auslassen, für validierung und test
        val_t = t_idx[5::10]  # alle 10 Zeitschritte ab dem 5. für Validierung
        test_t = t_idx[9::10]  # alle 10 Zeitschritte ab dem 9. für Test
        train_t = np.setdiff1d(
            t_idx, np.concatenate([val_t, test_t])
        )  # Rest für Training

        with h5py.File(self.data_dir / "force_t0001.h5", "r") as f:
            x_force = np.asarray(f["xcoor"], dtype=np.float32)
            x_force_offset = len(x) - len(x_force)
        force_pad = np.zeros_like(vel)
        force_pad[:, :, x_force_offset:, :] = force

        # Entdimensionalisierung der Daten
        x_dim = x / L_REF
        y_dim = y / L_REF
        t_dim = t / T_REF
        vel_dim = vel / U_REF
        pres_dim = pres / (U_REF**2)
        force_dim = force_pad / (U_REF**2 / L_REF)
        visc_dim = visc / (U_REF * L_REF)
        if self.vertical_terms:
            if self.vertical_momentum:
                w_uz_dim = (w_uz * L_REF / U_REF**2).T  # (n_t, y, x) -> (x, y, n_t) wie die anderen Felder
                w_vz_dim = (w_vz * L_REF / U_REF**2).T  # (n_t, y, x) -> (x, y, n_t) wie die anderen Felder
            wz_dim = (w_z * L_REF / U_REF).T  # (n_t, y, x) -> (x, y, n_t) wie die anderen Felder

        self.ref = {
            "L_REF": L_REF,
            "T_REF": T_REF,
            "U_REF": U_REF,
        }

        x_norm, x_min, x_max = normalize_data(x_dim)
        y_norm, y_min, y_max = normalize_data(y_dim)
        t_norm, t_min, t_max = normalize_data(t_dim)

        x_scale = float(2.0 / (x_max - x_min))
        y_scale = float(2.0 / (y_max - y_min))
        t_scale = float(2.0 / (t_max - t_min))
        self.scales = (x_scale, y_scale, t_scale)

        self.X, self.Y, self.T = np.meshgrid(
            x_norm, y_norm, t_norm, indexing="ij"
        )  # X, Y, T (301, 30, n_t)

        self.X_phys, self.Y_phys, self.T_phys = np.meshgrid(
            x, y, t, indexing="ij"
        )  # zum plotten der physikalischen Lösung

        # without transpose it would be (y, x)
        u_true = vel_dim[:, :, :, 0].T  # u (nt, 30, 301).T -> (301, 100, nt)
        v_true = vel_dim[:, :, :, 1].T  # v (nt, 30, 301).T -> (301, 100, nt)
        p_true = pres_dim[:, :, :, 0].T  # p (301, 100, nt)
        force_x = force_dim[:, :, :, 0].T
        force_y = force_dim[:, :, :, 1].T
        visc = visc_dim[:, :, :, 0].T

        u_eval = (vel_raw[:, :, :, 0] / U_REF).T
        v_eval = (vel_raw[:, :, :, 1] / U_REF).T
        p_eval = (pres_raw[:, :, :, 0] / U_REF**2).T
        self.true_dict = {"u": u_eval, "v": v_eval, "p": p_eval}

        # Rotormaske, wo sind die Turbinen?
        F_mag = (
            np.mean(force_pad[:, :, :, 0], axis=0) ** 2
            + np.mean(force_pad[:, :, :, 1], axis=0) ** 2
        )  # |F| in (y, x), evtl. über t gemittelt
        mask = F_mag > 0.05 * F_mag.max()  # Schwellwert, z.B. ein paar Prozent
        labels, n = ndimage.label(mask)  # n sollte 15 sein
        assert n == 15, f"Erwartet 15 Turbinen, gefunden {n}."
        centers = ndimage.center_of_mass(F_mag, labels, range(1, n + 1))
        centers_m = np.array([[np.interp(c[0], np.arange(len(y)), y), np.interp(c[1], np.arange(len(x)), x)] for c in centers])

        # Datenpunkte: Kegel vor den Turbinen, Lidar-Strahlen oder zufällig im ganzen Gebiet
        if self.sampling_near_turbine == "cone":
            cone_mask = np.zeros_like(F_mag, dtype=bool)
            for center in centers:
                center_y, center_x = int(center[0]), int(center[1])
                for y_f in range(F_mag.shape[0]):
                    for x_f in range(F_mag.shape[1]):
                        dy = center_y - y_f
                        dx = (
                            center_x - x_f
                        )  # Invertiere dx, um die Richtung zu berücksichtigen
                        distance = np.sqrt(dx**2 + dy**2)
                        if (
                            distance <= self.radius
                            and np.abs(np.arctan2(dy, dx)) <= self.cone_angle
                        ):
                            cone_mask[y_f, x_f] = True
            # sample data in cone
            ys, xs = np.where(cone_mask)
            idx = self.rng.choice(len(xs), size=self.n_train, replace=False)
            # -> xs[idx], ys[idx]
            x_data, y_data = xs[idx], ys[idx]
            
            t_data = self.rng.choice(train_t, size=self.n_train)

            coords_data = np.column_stack(
                            [x_norm[x_data], y_norm[y_data], t_norm[t_data]]
                        )
            targets_data = np.column_stack(
                [u_true[x_data, y_data, t_data], v_true[x_data, y_data, t_data]]
            )

            

        elif self.sampling_near_turbine == "beams":
            samples = lidar_beam_points(centers_m, train_t, n_beams=13, opening_deg=42.0, r_min=30.0, r_max=540.0, dr=30.0, beams_per_snapshot=self.beams_per_snapshot)

            uv_true = np.stack([u_true, v_true], axis=-1)        # (x, y, t, 2)
            interp = RegularGridInterpolator((x, y, np.arange(n_t)), uv_true)

            targets_data = interp(samples)
            coords_data = np.column_stack([np.interp(samples[:, 0], x, x_norm), np.interp(samples[:, 1], y, y_norm), t_norm[samples[:, 2].astype(int)]])
        
        elif self.sampling_near_turbine == "random":
            x_data = self.rng.integers(0, len(x), size=self.n_train)
            y_data = self.rng.integers(0, len(y), size=self.n_train)
            t_data = self.rng.choice(train_t, size=self.n_train)
            
            coords_data = np.column_stack(
                            [x_norm[x_data], y_norm[y_data], t_norm[t_data]]
                        )
            targets_data = np.column_stack(
                [u_true[x_data, y_data, t_data], v_true[x_data, y_data, t_data]]
            )

    
        else:
            raise ValueError(f"Unbekanntes sampling: {self.sampling_near_turbine!r} (erlaubt: cone, beams, random)")

        # sample collocation points also around turbine
        rotor = ndimage.binary_dilation(
            mask, iterations=3
        )  # erweitere die Maske um die Turbine herum
        ys_r, xs_r = np.where(rotor)
        n_rot = int(
            self.rotor_col_frac * self.n_col
        )  # 20% der Punkte in der Nähe der Turbine
        n_uni = self.n_col - n_rot  # Rest der Punkte zufällig im Bereich
        i_rot = self.rng.integers(0, len(xs_r), size=n_rot)
        t_col = self.rng.choice(train_t, size=self.n_col)

        if self.interpolation:
            hx = x_norm[1] - x_norm[0]
            hy = y_norm[1] - y_norm[0]
            xc = np.concatenate(
                [
                    self.rng.uniform(-1, 1, n_uni),  # gleichverteilt
                    x_norm[xs_r[i_rot]]
                    + self.rng.uniform(-hx / 2, hx / 2, n_rot),  # Rotorzelle + Wackeln
                ]
            )
            yc = np.concatenate(
                [
                    self.rng.uniform(-1, 1, n_uni),
                    y_norm[ys_r[i_rot]] + self.rng.uniform(-hy / 2, hy / 2, n_rot),
                ]
            )
            coords_col = np.column_stack(
                [np.clip(xc, -1, 1), np.clip(yc, -1, 1), t_norm[t_col]]
            )

            grid = (x_norm, y_norm, t_norm)
            f_x = RegularGridInterpolator(grid, force_x, method="linear")(
                coords_col
            )
            f_y = RegularGridInterpolator(grid, force_y, method="linear")(
                coords_col
            )
            nu_t = RegularGridInterpolator(grid, visc, method="linear")(coords_col)

            if self.vertical_terms:
                w_z_col = RegularGridInterpolator(grid, wz_dim, method="linear")(coords_col)
                if self.vertical_momentum:
                    w_uz_col = RegularGridInterpolator(grid, w_uz_dim, method="linear")(coords_col)
                    w_vz_col = RegularGridInterpolator(grid, w_vz_dim, method="linear")(coords_col)
        else:
            x_col = np.concatenate(
                [self.rng.integers(0, len(x), size=n_uni), xs_r[i_rot]]
            )
            y_col = np.concatenate(
                [self.rng.integers(0, len(y), size=n_uni), ys_r[i_rot]]
            )
            coords_col = np.column_stack([x_norm[x_col], y_norm[y_col], t_norm[t_col]])
            f_x = force_x[x_col, y_col, t_col]
            f_y = force_y[x_col, y_col, t_col]
            nu_t = visc[x_col, y_col, t_col]
            if self.vertical_terms:
                w_z_col = wz_dim[x_col, y_col, t_col]
                if self.vertical_momentum:
                    w_uz_col = w_uz_dim[x_col, y_col, t_col]
                    w_vz_col = w_vz_dim[x_col, y_col, t_col]

        # Immer 6 Spalten, damit physics.py nicht unterscheiden muss: abgeschaltete Terme sind 0
        if not self.vertical_terms:
            w_z_col = np.zeros(len(coords_col))
        if not self.vertical_momentum:
            w_uz_col = np.zeros(len(coords_col))
            w_vz_col = np.zeros(len(coords_col))

        self._build_tensors(
            coords_col=coords_col,
            coords_data=coords_data,
            targets_data=targets_data,
            pde_terms=np.column_stack([f_x, f_y, nu_t, w_z_col, w_uz_col, w_vz_col]),
        )

        # Validierung (Modellauswahl) und Test (finaler Vergleich) auf zurückgehaltenen Zeitschritten
        self.val_t, self.test_t, self.train_t = val_t, test_t, train_t
        self.test_batch = self._grid_batch(test_t, u_eval, v_eval, p_eval)
        self.val_batch = self._grid_batch(val_t, u_eval, v_eval, p_eval)
