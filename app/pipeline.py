"""Everything the app computes: loading Samson, hiding test nets, running the
trained unmixing model, finding camouflage and scoring the result.

The model is the CamoUnmixingNet trained in notebook/camouflag-net-hsi.ipynb
(cells 18-22). Its weights are loaded from model/weights.npz and run with
numpy, which gives the same output as PyTorch (checked to 1e-6).
"""
from __future__ import annotations

import base64
import json
import re
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter, label

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL = ROOT / "model"
NOTEBOOK = ROOT / "notebook" / "camouflag-net-hsi.ipynb"

COLORS = {"Tree": "#2f7d4f", "Soil": "#c0892f", "Water": "#2f6db0", "Net": "#d63a2f"}
MAX_UPLOAD_PIXELS = 512 * 512


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def _read_hdr(path: Path) -> dict:
    """Parse an ENVI header, including multi-line {...} values."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    hdr, key, buf = {}, None, []
    for line in text.splitlines():
        if key is not None:
            buf.append(line)
            if "}" in line:
                hdr[key] = " ".join(buf)
                key, buf = None, []
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip().lower(), v.strip()
            if v.startswith("{") and "}" not in v:
                key, buf = k, [v]
            else:
                hdr[k] = v
    return hdr


class Samson:
    """The raw Samson cube plus its ground truth, as downloaded from Kaggle."""

    def __init__(self, base: Path):
        hdr = _read_hdr(base / "Data_Envi" / "samson_1.img.hdr")
        self.W, self.H, self.B = int(hdr["samples"]), int(hdr["lines"]), int(hdr["bands"])
        dtypes = {"1": np.uint8, "2": np.int16, "3": np.int32, "4": np.float32,
                  "5": np.float64, "12": np.uint16}
        dt = np.dtype(dtypes[hdr["data type"]]).newbyteorder(
            ">" if hdr.get("byte order", "0") == "1" else "<")
        raw = np.fromfile(base / "Data_Envi" / "samson_1.img", dtype=dt)
        inter = hdr.get("interleave", "bsq").lower()
        if inter == "bil":
            cube = raw.reshape(self.H, self.B, self.W).transpose(0, 2, 1)
        elif inter == "bip":
            cube = raw.reshape(self.H, self.W, self.B)
        else:
            cube = raw.reshape(self.B, self.H, self.W).transpose(1, 2, 0)
        cube = np.clip(cube.astype(np.float32), 0, None)
        self.cube = cube / cube.max()                      # same as the notebook
        self.negatives = int((raw < 0).sum())

        wl = re.findall(r"[-+]?\d*\.\d+|\d+", hdr.get("wavelength", ""))
        self.wavelengths = (np.array(wl, dtype=np.float32) if len(wl) == self.B
                            else np.linspace(401, 889, self.B).astype(np.float32))

        gt = sio.loadmat(base / "GroundTruth" / "end3.mat")
        A = gt["A"].astype(np.float32)
        self.At = A.reshape(3, self.H, self.W).transpose(0, 2, 1)  # notebook: "transposed"
        self.M = gt["M"].astype(np.float32)                         # (bands, 3) true signatures

        # Mean spectrum of nearly pure pixels for each material (notebook cell 16)
        self.sigs = np.array([self.cube[self.At[i] > 0.8].mean(axis=0) for i in range(3)])

        # Name the three materials from their spectra instead of trusting file order:
        # tree = brightest in near-infrared, water = darkest overall, soil = the rest.
        nir = self.sigs[:, 100:].mean(axis=1)
        tree = int(np.argmax(nir))
        water = int(np.argmin(np.where(np.arange(3) == tree, np.inf, self.sigs.mean(axis=1))))
        soil = ({0, 1, 2} - {tree, water}).pop()
        self.names = [""] * 3
        self.names[tree], self.names[water], self.names[soil] = "Tree", "Water", "Soil"
        self.tree_i = tree

        # Simulated camouflage net (notebook cell 16): leaf spectrum, near-infrared cut by 45%
        self.net = self.sigs[tree].copy()
        self.net[95:] *= 0.55
        self.net_cut_nm = float(self.wavelengths[95])


class Model:
    """CamoUnmixingNet: 156 bands -> 128 -> 64 -> 4 percentages (softmax), decoder 4 -> 156."""

    def __init__(self, path: Path):
        w = np.load(path)
        self.w = {k: w[k].astype(np.float32) for k in w.files}
        self.layers = [self.w["encoder_0_weight"].shape[1], self.w["encoder_0_weight"].shape[0],
                       self.w["encoder_2_weight"].shape[0], self.w["encoder_4_weight"].shape[0]]
        self.params = int(sum(v.size for v in self.w.values()))
        self.decoder = self.w["decoder_weight"]            # (bands, 4) learned signatures

    def predict(self, x: np.ndarray) -> np.ndarray:
        w = self.w
        h = np.maximum(x @ w["encoder_0_weight"].T + w["encoder_0_bias"], 0)
        h = np.maximum(h @ w["encoder_2_weight"].T + w["encoder_2_bias"], 0)
        z = h @ w["encoder_4_weight"].T + w["encoder_4_bias"]
        z = np.exp(z - z.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)


def _training_log() -> list[dict]:
    """Read the loss values printed while training CamoUnmixingNet in the notebook."""
    try:
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    except Exception:
        return []
    pattern = re.compile(r"Epoch \[(\d+)/(\d+)\] \| Loss: ([\d.]+)")
    log = []
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            text = "".join(out.get("text", []))
            found = pattern.findall(text)
            if found:
                log = [{"epoch": int(e), "of": int(n), "loss": float(v)} for e, n, v in found]
    return log


# --------------------------------------------------------------------------
# App state
# --------------------------------------------------------------------------
SAMSON = Samson(DATA / "Samson_Dataset")
NET_MODEL = Model(MODEL / "weights.npz")
TRAIN_LOG = _training_log()

# Order of the model's 4 outputs = order of the ground truth (notebook cell 18) + Net
CLASSES = SAMSON.names + ["Net"]

_exported = np.load(DATA / "scene_data.npz")
TRAINING_SCENE = _exported["Xi"].astype(np.float32)
TRAINING_TRUTH = _exported["truth"].astype(np.float32)

SCENES: "OrderedDict[str, dict]" = OrderedDict()   # recent analysed scenes, for pixel lookups
UPLOADS: "OrderedDict[str, dict]" = OrderedDict()


def _remember(store: OrderedDict, key: str, value: dict, keep: int = 8):
    store[key] = value
    store.move_to_end(key)
    while len(store) > keep:
        store.popitem(last=False)


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def _band(nm: float) -> int:
    return int(np.argmin(np.abs(SAMSON.wavelengths - nm)))


def _stretch(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, 2), np.percentile(img, 98)
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)


def _sad_deg(a: np.ndarray, b: np.ndarray) -> float:
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _red_edge(spec: np.ndarray) -> float:
    """Near-infrared / red ratio. Healthy leaves jump a lot; netting does not."""
    nir = spec[(SAMSON.wavelengths >= 750) & (SAMSON.wavelengths <= 880)].mean()
    red = spec[(SAMSON.wavelengths >= 650) & (SAMSON.wavelengths <= 680)].mean()
    return float(nir / (red + 1e-8))


def info() -> dict:
    s = SAMSON
    ref = {name: s.sigs[i] for i, name in enumerate(s.names)}
    ref["Net"] = s.net
    return {
        "scene": {"name": "Samson", "height": s.H, "width": s.W, "bands": s.B,
                  "wavelength_min": float(s.wavelengths[0]), "wavelength_max": float(s.wavelengths[-1]),
                  "negative_values_clipped": s.negatives},
        "wavelengths": s.wavelengths.round(1).tolist(),
        "classes": CLASSES,
        "colors": COLORS,
        "signatures": {k: v.round(5).tolist() for k, v in ref.items()},
        "net_recipe": {"based_on": "Tree", "nir_cut_from_nm": round(s.net_cut_nm, 1), "nir_kept": 0.55},
        "red_edge": {"Tree": round(_red_edge(s.sigs[s.tree_i]), 2), "Net": round(_red_edge(s.net), 2)},
        "model": {
            "name": "CamoUnmixingNet",
            "kind": "Unmixing autoencoder (MLP)",
            "layers": NET_MODEL.layers,
            "params": NET_MODEL.params,
            "input": f"All {NET_MODEL.layers[0]} bands of one pixel",
            "output": "4 percentages that add up to 100%",
            "loss": "MSE on percentages + 0.5 × MSE on rebuilt pixel",
            "optimizer": "Adam, rate 0.001",
            "batch_size": 64,
            "epochs": TRAIN_LOG[-1]["of"] if TRAIN_LOG else 40,
            "trained_on": "Samson with 2 simulated nets (the 'Training scene')",
        },
        "training_log": TRAIN_LOG,
    }


# --------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------
def _truth_abundances(truth: np.ndarray) -> np.ndarray:
    a4 = np.zeros((4, SAMSON.H, SAMSON.W), dtype=np.float32)
    a4[:3] = SAMSON.At * (1.0 - truth[None])
    a4[3] = truth
    return a4


def build_scene(base: str, nets: list[dict]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Returns cube (H, W, B), true net fraction (H, W) or None, true 4-class map or None."""
    if base == "training":
        cube, truth = TRAINING_SCENE.copy(), TRAINING_TRUTH.copy()
    elif base == "clean":
        cube, truth = SAMSON.cube.copy(), np.zeros((SAMSON.H, SAMSON.W), np.float32)
    elif base.startswith("upload:") and base[7:] in UPLOADS:
        cube, truth = UPLOADS[base[7:]]["cube"].copy(), None
    else:
        raise ValueError("Unknown scene. Upload it again or pick another scene.")

    H, W = cube.shape[:2]
    if truth is None and nets:
        truth = np.zeros((H, W), np.float32)   # uploaded scene: we only know the nets we add
    for n in nets:
        size = int(np.clip(n.get("size", 8), 1, 40))
        f = float(np.clip(n.get("strength", 0.8), 0.05, 1.0))
        r0 = int(np.clip(int(n["row"]) - size // 2, 0, H - 1))
        c0 = int(np.clip(int(n["col"]) - size // 2, 0, W - 1))
        r1, c1 = min(H, r0 + size), min(W, c0 + size)
        # Same mixing as the notebook: pixel = (1 - f) * pixel + f * net
        cube[r0:r1, c0:c1] = (1 - f) * cube[r0:r1, c0:c1] + f * SAMSON.net
        truth[r0:r1, c0:c1] = f + (1 - f) * truth[r0:r1, c0:c1]

    abund = _truth_abundances(truth) if truth is not None and (H, W) == (SAMSON.H, SAMSON.W) else None
    return cube, truth, abund


def upload(raw: bytes, filename: str) -> dict:
    import io
    buf = io.BytesIO(raw)
    try:
        obj = np.load(buf, allow_pickle=False)
    except Exception as e:
        raise ValueError(f"Could not read the file as .npy or .npz ({e}).")
    if isinstance(obj, np.lib.npyio.NpzFile):
        arrays = {k: obj[k] for k in obj.files}
        cube = next((arrays[k] for k in ("Xi", "cube", "X") if k in arrays), None)
        if cube is None:
            cube = next((a for a in arrays.values() if a.ndim == 3), None)
    else:
        cube = obj
    if cube is None or cube.ndim != 3:
        raise ValueError("Need a 3-D array shaped (rows, cols, bands).")
    if cube.shape[2] != SAMSON.B and cube.shape[0] == SAMSON.B:
        cube = cube.transpose(1, 2, 0)
    if cube.shape[2] != SAMSON.B:
        raise ValueError(f"The model needs {SAMSON.B} bands; this file has shape {cube.shape}.")
    if cube.shape[0] * cube.shape[1] > MAX_UPLOAD_PIXELS:
        raise ValueError("Scene is too large (limit is 512 × 512 pixels).")
    cube = np.clip(np.nan_to_num(cube.astype(np.float32)), 0, None)
    if cube.max() > 1.0:
        cube = cube / cube.max()   # same normalisation as the notebook
    uid = uuid.uuid4().hex[:10]
    _remember(UPLOADS, uid, {"cube": cube, "name": filename})
    return {"id": uid, "name": filename, "height": int(cube.shape[0]), "width": int(cube.shape[1])}


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def _letters(i: int) -> str:
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def analyze(base: str, nets: list[dict], threshold: float, min_pixels: int = 3) -> dict:
    cube, truth, abund_true = build_scene(base, nets)
    H, W, B = cube.shape
    pred = NET_MODEL.predict(cube.reshape(-1, B)).reshape(H, W, 4)
    recon = pred.reshape(-1, 4) @ NET_MODEL.decoder.T
    flat = cube.reshape(-1, B)
    cos = (recon * flat).sum(1) / (np.linalg.norm(recon, axis=1) * np.linalg.norm(flat, axis=1) + 1e-8)
    rebuild_deg = float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean())

    frac = pred[..., 3]
    flag = frac >= threshold
    sid = uuid.uuid4().hex[:10]
    _remember(SCENES, sid, {"cube": cube, "pred": pred, "truth": truth, "abund": abund_true})

    # Pictures of the scene
    natural = np.stack([_stretch(cube[..., _band(nm)]) for nm in (640, 550, 460)], -1)
    cir = np.stack([_stretch(cube[..., _band(nm)]) for nm in (830, 650, 550)], -1)
    vis = (SAMSON.wavelengths >= 420) & (SAMSON.wavelengths <= 680)
    gray = _stretch(cube[..., vis].mean(-1))

    # Camouflage detections = connected groups of flagged pixels
    lab, n = label(flag, structure=np.ones((3, 3)))
    tree_ratio = _red_edge(SAMSON.sigs[SAMSON.tree_i])
    mask = truth > 0 if truth is not None else None
    dets = []
    for k in range(1, n + 1):
        px = lab == k
        if px.sum() < min_pixels:
            continue
        rows, cols = np.where(px)
        comp = pred[px].mean(0)
        others = sorted(((CLASSES[i], float(comp[i])) for i in range(3)), key=lambda t: -t[1])
        ratio = _red_edge(cube[px].mean(0))
        d = {
            "box": [int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())],
            "center": [int(round(rows.mean())), int(round(cols.mean()))],
            "pixels": int(px.sum()),
            "mean_net": float(frac[px].mean()),
            "peak_net": float(frac[px].max()),
            "rest": [{"name": nm, "share": v} for nm, v in others],
            "red_edge_vs_tree": float(ratio / tree_ratio),
        }
        if mask is not None:
            d["matches_hidden_net"] = float(mask[px].mean())
        dets.append(d)
    dets.sort(key=lambda d: (-d["mean_net"] * np.sqrt(d["pixels"])))
    for i, d in enumerate(dets):
        d["name"] = f"Net {_letters(i)}"

    # Hidden nets that the model did not find
    hidden = []
    if mask is not None and mask.any():
        hl, hn = label(mask, structure=np.ones((3, 3)))
        for k in range(1, hn + 1):
            px = hl == k
            rows, cols = np.where(px)
            hidden.append({
                "box": [int(rows.min()), int(cols.min()), int(rows.max()), int(cols.max())],
                "strength": float(truth[px].mean()),
                "found": float(flag[px].mean()),
                "model_mean_net": float(frac[px].mean()),
                "background": CLASSES[int(np.argmax(SAMSON.At[:, px].mean(1)))]
                if (H, W) == (SAMSON.H, SAMSON.W) else None,
            })

    # Scores against the known answer
    metrics = None
    if mask is not None:
        metrics = {
            "hidden_net_pixels": int(mask.sum()),
            "flagged_pixels": int(flag.sum()),
            "found": float(flag[mask].mean()) if mask.any() else None,
            "false_alarms": float(flag[~mask].mean()) if (~mask).any() else None,
            "precision": float(mask[flag].mean()) if flag.any() else None,
        }
    accuracy = []
    for i, name in enumerate(CLASSES):
        row = {"name": name}
        if abund_true is not None:
            err = pred[..., i] - abund_true[i]
            row["rmse"] = float(np.sqrt((err ** 2).mean()))
            row["mae"] = float(np.abs(err).mean())
            row["true_avg"] = float(abund_true[i].mean())
        refsig = SAMSON.M[:, i] if i < 3 else SAMSON.net
        row["signature_angle"] = _sad_deg(NET_MODEL.decoder[:, i], refsig)
        accuracy.append(row)

    return {
        "scene_id": sid,
        "base": base,
        "height": H, "width": W,
        "threshold": threshold,
        "images": {"natural": _b64(natural * 255), "cir": _b64(cir * 255), "gray": _b64(gray * 255)},
        "maps": {CLASSES[i]: _b64(np.round(pred[..., i] * 255)) for i in range(4)},
        "truth": _b64(np.round(truth * 255)) if truth is not None else None,
        "scene_avg": {CLASSES[i]: float(pred[..., i].mean()) for i in range(4)},
        "true_avg": {CLASSES[i]: float(abund_true[i].mean()) for i in range(4)} if abund_true is not None else None,
        "detections": dets,
        "hidden_nets": hidden,
        "metrics": metrics,
        "accuracy": accuracy,
        "rebuild_error_deg": rebuild_deg,
    }


def pixel(scene_id: str, row: int, col: int) -> dict:
    s = SCENES.get(scene_id)
    if s is None:
        raise KeyError("Scene expired, run the analysis again.")
    H, W = s["pred"].shape[:2]
    row, col = int(np.clip(row, 0, H - 1)), int(np.clip(col, 0, W - 1))
    spec = s["cube"][row, col]
    p = s["pred"][row, col]
    out = {
        "row": row, "col": col,
        "spectrum": spec.round(5).tolist(),
        "percent": {CLASSES[i]: float(p[i]) for i in range(4)},
        "red_edge_vs_tree": _red_edge(spec) / _red_edge(SAMSON.sigs[SAMSON.tree_i]),
    }
    if s["abund"] is not None:
        out["true_percent"] = {CLASSES[i]: float(s["abund"][i, row, col]) for i in range(4)}
    return out


def random_nets(count: int, size: int, strength: float, background: str | None, seed: int | None):
    """Pick spots for test nets, optionally only where a given material dominates."""
    rng = np.random.default_rng(seed)
    H, W = SAMSON.H, SAMSON.W
    ok = np.ones((H, W), bool)
    if background in SAMSON.names:
        ok = SAMSON.At[SAMSON.names.index(background)] > 0.6
    m = size // 2 + 1
    ok[:m], ok[-m:], ok[:, :m], ok[:, -m:] = False, False, False, False
    nets = []
    for _ in range(count):
        cand = np.argwhere(ok)
        if not len(cand):
            break
        r, c = cand[rng.integers(len(cand))]
        nets.append({"row": int(r), "col": int(c), "size": size, "strength": strength})
        ok[max(0, r - size - 3):r + size + 4, max(0, c - size - 3):c + size + 4] = False
    return nets
