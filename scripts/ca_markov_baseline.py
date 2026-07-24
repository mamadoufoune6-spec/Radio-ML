import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.fits_dataset
import src.metric


CUBE_SIZE = (64, 128, 128)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quick CA-Markov baseline over spectral slices of normalised radio FITS cubes."
    )
    parser.add_argument("--train-root", default="Data/phangs_alma_train")
    parser.add_argument("--eval-root", default="Data/phangs_alma_eval")
    parser.add_argument("--output-dir", default="baseline_runs/ca_markov")
    parser.add_argument(
        "--normalization",
        choices=src.fits_dataset.NORMALIZATION_MODES,
        default="legacy_standard",
    )
    parser.add_argument("--normalization-stats", default=None)
    parser.add_argument("--num-states", type=int, default=9)
    parser.add_argument("--max-train-cubes", type=int, default=12)
    parser.add_argument("--max-eval-cubes", type=int, default=4)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--freq-index", type=int, default=None)
    parser.add_argument("--ca-weight", type=float, default=0.65)
    parser.add_argument("--laplace", type=float, default=1.0)
    parser.add_argument("--quantile-sample", type=int, default=250000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_cubes(root, limit, normalization="legacy_standard", normalization_stats=None):
    dataset = src.fits_dataset.FITSCubeDataset(
        root=root,
        out_f=CUBE_SIZE[0],
        out_h=CUBE_SIZE[1],
        out_w=CUBE_SIZE[2],
        deterministic=True,
        normalization=normalization,
        normalization_stats=normalization_stats,
    )
    cubes = []
    paths = []
    for idx in range(min(limit, len(dataset))):
        x, valid, path = dataset[idx]
        cubes.append((x.squeeze(0).numpy(), valid.squeeze(0).numpy().astype(bool)))
        paths.append(path)
    return cubes, paths


def fit_quantile_bins(cubes, num_states, sample_size, seed):
    rng = np.random.default_rng(seed)
    samples = []
    per_cube = max(1, sample_size // max(len(cubes), 1))
    for cube, valid in cubes:
        values = cube[valid & np.isfinite(cube)]
        if values.size == 0:
            continue
        take = min(per_cube, values.size)
        samples.append(rng.choice(values, size=take, replace=False))

    if not samples:
        raise ValueError("No valid voxels were available for quantile bin fitting.")

    values = np.concatenate(samples)
    quantiles = np.linspace(0.0, 1.0, num_states + 1)[1:-1]
    edges = np.quantile(values, quantiles)
    edges = np.unique(edges.astype(np.float32))
    if edges.size < num_states - 1:
        lo, hi = np.percentile(values, [1.0, 99.0])
        if np.isclose(lo, hi):
            hi = lo + 1.0
        edges = np.linspace(lo, hi, num_states + 1, dtype=np.float32)[1:-1]
    return edges


def quantize(cube, edges):
    return np.digitize(cube, edges, right=False).astype(np.int16)


def fit_transition_matrix(cubes, edges, num_states, laplace):
    counts = np.full((num_states, num_states), laplace, dtype=np.float64)
    for cube, valid in cubes:
        states = quantize(cube, edges)
        source = states[:-1]
        target = states[1:]
        pair_valid = valid[:-1] & valid[1:]
        flat = (source[pair_valid] * num_states + target[pair_valid]).astype(np.int64)
        counts += np.bincount(flat, minlength=num_states * num_states).reshape(num_states, num_states)
    return counts / counts.sum(axis=1, keepdims=True)


def neighbour_fractions(state_map, num_states):
    padded = np.pad(state_map, 1, mode="edge")
    counts = np.zeros((*state_map.shape, num_states), dtype=np.float32)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    h, w = state_map.shape
    for dy, dx in offsets:
        neigh = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        for state in range(num_states):
            counts[:, :, state] += neigh == state
    return counts / float(len(offsets))


def predict_next_state(prev_state, transition, ca_weight):
    markov_scores = np.log(transition[prev_state] + 1e-12)
    ca_scores = neighbour_fractions(prev_state, transition.shape[0])
    scores = markov_scores + ca_weight * ca_scores
    return np.argmax(scores, axis=-1).astype(np.int16)


def state_midpoints(edges):
    bounds = np.concatenate(([-np.inf], edges, [np.inf])).astype(np.float32)
    finite_lo = edges[0] if edges.size else -1.0
    finite_hi = edges[-1] if edges.size else 1.0
    mids = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        if not np.isfinite(lo):
            lo = finite_lo - max(abs(finite_lo), 1.0)
        if not np.isfinite(hi):
            hi = finite_hi + max(abs(finite_hi), 1.0)
        mids.append((lo + hi) / 2.0)
    return np.asarray(mids, dtype=np.float32)


def predict_cube(cube, valid, edges, transition, ca_weight):
    states = quantize(cube, edges)
    mids = state_midpoints(edges)
    pred_states = np.empty_like(states)
    pred_states[0] = states[0]
    for freq in range(1, states.shape[0]):
        pred_states[freq] = predict_next_state(states[freq - 1], transition, ca_weight)
    pred = mids[pred_states]
    pred[~valid] = 0.0
    return pred, pred_states


def ca_quality_metrics(cube, pred, valid):
    target_t = torch.from_numpy(cube).float().unsqueeze(0).unsqueeze(0)
    pred_t = torch.from_numpy(pred).float().unsqueeze(0).unsqueeze(0)
    valid_t = torch.from_numpy(valid.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    eval_mask = valid_t.bool()
    eval_mask[:, :, 0] = False
    signal_mask = src.metric.signal_region_mask(target_t, valid_t) & eval_mask

    target_corr = src.metric.spectral_correlation_matrix(target_t, valid_t)
    pred_corr = src.metric.spectral_correlation_matrix(pred_t, valid_t)
    spectral_correlation_mae = (pred_corr - target_corr).abs().mean()

    return {
        "mse": float(src.metric.masked_mse(pred_t, target_t, eval_mask).item()),
        "mae": float(src.metric.masked_mae(pred_t, target_t, eval_mask).item()),
        "signal_region_mse": float(src.metric.masked_mse(pred_t, target_t, signal_mask).item()),
        "signal_region_mae": float(src.metric.masked_mae(pred_t, target_t, signal_mask).item()),
        "psnr": float(src.metric.psnr(pred_t, target_t, eval_mask).item()),
        "ssim": float(src.metric.ssim(pred_t, target_t, eval_mask).item()),
        "spectral_correlation_mae": float(spectral_correlation_mae.item()),
        "signal_voxels": int(signal_mask.sum().item()),
    }


def evaluate(cubes, paths, edges, transition, ca_weight):
    rows = []
    for cube, valid, path in [(c, v, p) for (c, v), p in zip(cubes, paths)]:
        pred, _ = predict_cube(cube, valid, edges, transition, ca_weight)
        metrics = ca_quality_metrics(cube, pred, valid)
        metrics["path"] = path
        metrics["signal_mse"] = metrics["signal_region_mse"]
        metrics["signal_mae"] = metrics["signal_region_mae"]
        rows.append(
            metrics
        )
    return rows


def robust_limits(*arrays):
    values = np.concatenate([arr[np.isfinite(arr)].ravel() for arr in arrays if np.isfinite(arr).any()])
    if values.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(values, [1.0, 99.0])
    if np.isclose(lo, hi):
        hi = lo + 1.0
    return float(lo), float(hi)


def save_png(path, source_path, cube, pred, pred_states, freq_index):
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return save_png_with_pillow(path, source_path, cube, pred, pred_states, freq_index)

    freq = cube.shape[0] // 2 if freq_index is None else freq_index
    freq = int(np.clip(freq, 1, cube.shape[0] - 1))
    error = np.abs(pred[freq] - cube[freq])
    lo, hi = robust_limits(cube[freq - 1], cube[freq], pred[freq])
    err_lo, err_hi = robust_limits(error)

    panels = [
        (f"Previous slice f{freq - 1}", cube[freq - 1], "magma", lo, hi),
        (f"Target slice f{freq}", cube[freq], "magma", lo, hi),
        (f"CA-Markov prediction f{freq}", pred[freq], "magma", lo, hi),
        ("Absolute error", error, "viridis", err_lo, err_hi),
        ("Predicted state map", pred_states[freq], "tab20", None, None),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(18, 4), constrained_layout=True)
    fig.suptitle(Path(source_path).name, fontsize=11)
    for ax, (title, image, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def normalise_to_uint8(image, vmin, vmax):
    scaled = (image - vmin) / max(vmax - vmin, 1e-6)
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0)
    return (np.clip(scaled, 0.0, 1.0) * 255).astype(np.uint8)


def colourise_heat(image):
    x = image.astype(np.float32) / 255.0
    red = np.clip(1.8 * x, 0.0, 1.0)
    green = np.clip(1.8 * (1.0 - np.abs(x - 0.55) * 1.8), 0.0, 1.0)
    blue = np.clip(1.4 * (1.0 - x), 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)


def make_pillow_panel(title, image, vmin, vmax, heat=True):
    from PIL import Image, ImageDraw

    pixels = normalise_to_uint8(image, vmin, vmax)
    rgb = colourise_heat(pixels) if heat else np.stack([pixels, pixels, pixels], axis=-1)
    panel = Image.fromarray(rgb).resize((300, 300), resample=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (300, 334), "white")
    canvas.paste(panel, (0, 34))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), title, fill=(20, 20, 20))
    return canvas


def save_png_with_pillow(path, source_path, cube, pred, pred_states, freq_index):
    from PIL import Image, ImageDraw

    freq = cube.shape[0] // 2 if freq_index is None else freq_index
    freq = int(np.clip(freq, 1, cube.shape[0] - 1))
    error = np.abs(pred[freq] - cube[freq])
    lo, hi = robust_limits(cube[freq - 1], cube[freq], pred[freq])
    err_lo, err_hi = robust_limits(error)
    state_lo, state_hi = 0.0, float(max(pred_states.max(), 1))

    panels = [
        make_pillow_panel(f"Previous f{freq - 1}", cube[freq - 1], lo, hi),
        make_pillow_panel(f"Target f{freq}", cube[freq], lo, hi),
        make_pillow_panel(f"CA-Markov f{freq}", pred[freq], lo, hi),
        make_pillow_panel("Absolute error", error, err_lo, err_hi),
        make_pillow_panel("Predicted state", pred_states[freq], state_lo, state_hi, heat=False),
    ]

    header_h = 34
    width = sum(panel.width for panel in panels)
    height = panels[0].height + header_h
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 9), Path(source_path).name, fill=(20, 20, 20))
    x_offset = 0
    for panel in panels:
        canvas.paste(panel, (x_offset, header_h))
        x_offset += panel.width

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def summarise(rows):
    keys = [
        "mse",
        "mae",
        "signal_region_mse",
        "signal_region_mae",
        "signal_mse",
        "signal_mae",
        "psnr",
        "ssim",
        "spectral_correlation_mae",
    ]
    summary = {}
    for key in keys:
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = float(np.mean(values)) if values else None
    summary["eval_cubes"] = len(rows)
    summary["signal_voxels"] = int(sum(row["signal_voxels"] for row in rows))
    return summary


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_cubes, train_paths = load_cubes(
        args.train_root, args.max_train_cubes, normalization=args.normalization,
        normalization_stats=getattr(args, "normalization_stats", None),
    )
    eval_cubes, eval_paths = load_cubes(
        args.eval_root, args.max_eval_cubes, normalization=args.normalization,
        normalization_stats=getattr(args, "normalization_stats", None),
    )
    edges = fit_quantile_bins(train_cubes, args.num_states, args.quantile_sample, args.seed)
    transition = fit_transition_matrix(train_cubes, edges, args.num_states, args.laplace)
    rows = evaluate(eval_cubes, eval_paths, edges, transition, args.ca_weight)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_idx = int(np.clip(args.sample_index, 0, len(eval_cubes) - 1))
    sample_cube, sample_valid = eval_cubes[sample_idx]
    sample_pred, sample_states = predict_cube(sample_cube, sample_valid, edges, transition, args.ca_weight)
    png_path = output_dir / "ca_markov_sample.png"
    save_png(png_path, eval_paths[sample_idx], sample_cube, sample_pred, sample_states, args.freq_index)

    payload = {
        "note": "CA-Markov treats spectral channels as ordered steps. This is a structural baseline, not a physical time-evolution model.",
        "config": vars(args),
        "train_paths": train_paths,
        "eval_paths": eval_paths,
        "quantile_edges": edges.tolist(),
        "transition_matrix": transition.tolist(),
        "summary": summarise(rows),
        "per_cube": rows,
        "sample_png": str(png_path).replace("\\", "/"),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload["summary"], indent=2))
    print(f"saved metrics: {metrics_path}")
    print(f"saved sample PNG: {png_path}")


if __name__ == "__main__":
    main()
