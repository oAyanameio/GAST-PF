"""Generate horizon-wise error curves for the GAST paper.

The figure compares the trained GAST checkpoint with the verified direct
MoFlow retrain on the same TrajImpute Easy/Hard test samples.  For each
horizon h, the plotted value is prefix minADE through h:

    min_k mean_{j <= h} ||y_hat[k,j] - y[j]||_2

for GAST's 20 candidates and MoFlow's K=20 candidates.  Scene curves are
averaged with equal weight across ETH, HOTEL, UNIV, ZARA1, and ZARA2.

Outputs:
  docs/figures/results/error_accumulation_horizon.{png,pdf}
  docs/figures/results/error_accumulation_horizon_data.json

Run from the repository root with the project environment, for example:
  CUDA_VISIBLE_DEVICES=2 PYTHONNOUSERSITE=1 \
    /home/lbh/.conda/envs/DeMo/bin/python \
    docs/tools/gen_error_accumulation_figure.py --device cuda:0
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader


REPO = Path(__file__).resolve().parents[2]
SCENES = ("ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2")
CONDITIONS = ("Easy", "Hard")
CONDITION_KEYS = {"Clean": "clean", "Easy": "easy", "Hard": "hard"}
GAST_ROOT = REPO / "outputs" / "formal_gast_seed2024_gpu2"
TRAJIMPUTE_ROOT = Path("/home/lbh/TrajImpute/dataset/TrajImpute")
MOFLOW_ROOT = Path("/home/lbh/MoFlow/results_trajimpute_K20_retrain")
HORIZONS = (3, 6, 9, 12)


def load_eval_module():
    path = REPO / "scripts" / "结果分析" / "evaluate_trajimpute_direct.py"
    spec = importlib.util.spec_from_file_location("gast_direct_eval", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load evaluator module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_dataset(condition: str, scene: str, datamodule):
    return datamodule.TrajImputeDataset(
        str(TRAJIMPUTE_ROOT), f"{scene}-M", condition, "test", obs_len=8, pred_len=12
    )


def checkpoint_path(condition: str, scene: str) -> Path:
    key = CONDITION_KEYS[condition]
    run = GAST_ROOT / key / f"GAST_{scene}_{key}_seed2024_uni"
    candidates = sorted((run / "eval").glob("**/results.json"))
    if len(candidates) != 1:
        raise RuntimeError(f"expected one result file under {run / 'eval'}, found {candidates}")
    payload = json.loads(candidates[0].read_text())
    path = Path(payload["meta"]["checkpoint"]["path"])
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint from results.json does not exist: {path}")
    return path


def prefix_ade(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return per-sample prefix ADE for horizons 1..H.

    prediction: [B,K,H,2] or [B,H,2]
    target: [B,H,2]
    """
    if prediction.ndim == 3:
        prediction = prediction[:, None]
    distance = torch.linalg.vector_norm(
        prediction - target[:, None, :, :], dim=-1
    )
    prefix = distance.cumsum(dim=-1) / torch.arange(
        1, distance.shape[-1] + 1, device=distance.device, dtype=distance.dtype
    )
    return prefix.min(dim=1).values


def load_moflow_cell(condition: str, scene: str) -> dict:
    """Load the direct MoFlow retrain's horizon-wise ADE artifact."""
    path = MOFLOW_ROOT / scene.lower() / f"{condition.lower()}.json"
    if not path.is_file():
        raise FileNotFoundError(f"MoFlow direct result not found: {path}")
    payload = json.loads(path.read_text())
    expected_protocol = "direct missing input (no imputation), K=20 minADE/minFDE"
    if payload.get("protocol") != expected_protocol:
        raise ValueError(f"unexpected MoFlow protocol in {path}: {payload.get('protocol')!r}")
    if payload.get("condition") != condition.lower():
        raise ValueError(f"unexpected MoFlow condition in {path}: {payload.get('condition')!r}")
    metrics = payload.get("metrics", {})
    if tuple(metrics.get("horizon_frames", ())) != HORIZONS:
        raise ValueError(f"unexpected MoFlow horizons in {path}: {metrics.get('horizon_frames')!r}")
    values = metrics.get("ADE_min")
    if values is None or len(values) != len(HORIZONS):
        raise ValueError(f"missing MoFlow ADE_min horizon values in {path}")
    return {
        "path": str(path),
        "n_samples": int(payload["n_trajs_evaluated"]),
        "ade_min": [float(value) for value in values],
    }


@torch.no_grad()
def evaluate_cell(
    condition: str, scene: str, evaluator_module, device: str,
    batch_size: int, num_workers: int,
):
    dataset = build_dataset(condition, scene, evaluator_module)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        collate_fn=evaluator_module.trajimpute_collate_fn,
    )
    model = evaluator_module.build_model("GAST", 20)
    checkpoint = checkpoint_path(condition, scene)
    evaluator_module.load_checkpoint(model, checkpoint, expected_variant="GAST")
    model = model.to(device).eval()

    gast_sum = torch.zeros(len(HORIZONS), dtype=torch.float64)
    n_samples = 0
    for batch in loader:
        batch_device = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        output = model(batch_device)
        prediction = output["new_y_hat"] if output.get("new_y_hat") is not None else output["y_hat"]
        target = batch_device["target"][:, 0, :, :2]
        prefix_curve = prefix_ade(prediction[..., :2], target)
        gast_curve = prefix_curve[:, [h - 1 for h in HORIZONS]].double().sum(dim=0).cpu()
        gast_sum += gast_curve
        n_samples += target.shape[0]

    return {
        "checkpoint": str(checkpoint),
        "n_samples": n_samples,
        "gast": (gast_sum / n_samples).tolist(),
    }


def plot_curves(data: dict, output_dir: Path):
    colors = {"GAST": "#0072B2", "MoFlow": "#D55E00"}
    styles = {"GAST": "-", "MoFlow": "--"}
    markers = {"GAST": "o", "MoFlow": "s"}
    horizons = np.asarray(HORIZONS)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    conditions = list(data)
    fig, axes = plt.subplots(
        1, len(conditions), figsize=(2.6 * len(conditions), 2.45), dpi=300,
        sharex=True, sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)

    for ax, condition in zip(axes, conditions):
        average = data[condition]["scene_arithmetic_mean"]
        for name, key in (("GAST", "gast"), ("MoFlow", "moflow")):
            ax.plot(
                horizons,
                average[key],
                color=colors[name],
                linestyle=styles[name],
                marker=markers[name],
                markersize=3.0,
                linewidth=1.45 if name == "GAST" else 1.2,
                label=name,
            )
        ax.set_title(condition)
        ax.set_xticks(HORIZONS)
        ax.set_xlim(3, 12)
        ax.grid(axis="y", linewidth=0.4, alpha=0.35)
        ax.text(0.02, 1.04, f"({chr(97 + CONDITIONS.index(condition))})", transform=ax.transAxes,
                fontweight="bold", va="bottom")

    axes[0].set_ylabel("Prefix minADE@h (m)")
    axes[0].set_xlabel("Prediction step h (0.4 s/step)")
    axes[-1].legend(frameon=False, loc="upper left", handlelength=2.2)
    fig.savefig(output_dir / "error_accumulation_horizon.png", bbox_inches="tight")
    fig.savefig(output_dir / "error_accumulation_horizon.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--outdir", default="docs/figures/results")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    args = parser.parse_args()

    output_dir = REPO / args.outdir
    output_dir.mkdir(parents=True, exist_ok=True)
    evaluator_module = load_eval_module()
    data = {
        "definition": {
            "metric": "prefix minADE@h",
            "formula": "min_k mean_{j=1..h} ||prediction[k,j] - target[j]||_2",
            "interpretation": "prefix best-of-20 average displacement error; not a cumulative sum",
            "aggregation": "ordinary arithmetic mean of the five scene-level curves",
            "gast": "best-of-20 candidate prefix ADE",
            "baseline": "MoFlow direct retrain, K=20, same Easy/Hard test artifacts",
            "comparison_caveat": (
                "MoFlow uses its own mask-aware feature construction and normalization; "
                "this is a reference model comparison, not a controlled architecture ablation"
            ),
            "horizon_steps": list(HORIZONS),
            "dt_seconds": 0.4,
        },
        "conditions": {},
    }

    for condition in args.conditions:
        cells = {}
        for scene in args.scenes:
            print(f"[evaluate] {condition} {scene}", flush=True)
            gast_cell = evaluate_cell(
                condition, scene, evaluator_module, args.device,
                args.batch_size, args.num_workers,
            )
            moflow_cell = load_moflow_cell(condition, scene)
            if gast_cell["n_samples"] != moflow_cell["n_samples"]:
                raise ValueError(
                    f"sample mismatch for {condition}/{scene}: "
                    f"GAST={gast_cell['n_samples']} MoFlow={moflow_cell['n_samples']}"
                )
            cells[scene] = {
                "n_samples": gast_cell["n_samples"],
                "checkpoint": gast_cell["checkpoint"],
                "moflow_result": moflow_cell["path"],
                "gast": gast_cell["gast"],
                "moflow": moflow_cell["ade_min"],
            }
        gast = np.asarray([cells[s]["gast"] for s in args.scenes], dtype=float)
        moflow = np.asarray([cells[s]["moflow"] for s in args.scenes], dtype=float)
        data["conditions"][condition] = {
            "scenes": cells,
            "scene_order": list(args.scenes),
            "scene_count": len(cells),
            "complete_five_scenes": set(args.scenes) == set(SCENES),
            "scene_arithmetic_mean": {
                "gast": gast.mean(axis=0).tolist(),
                "moflow": moflow.mean(axis=0).tolist(),
            },
        }

    data_path = output_dir / "error_accumulation_horizon_data.json"
    data_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    if set(args.conditions) == set(CONDITIONS) and set(args.scenes) == set(SCENES):
        plot_curves(data["conditions"], output_dir)
        print(f"[written] {output_dir / 'error_accumulation_horizon.png'}", flush=True)
        print(f"[written] {output_dir / 'error_accumulation_horizon.pdf'}", flush=True)
    else:
        print("[skip figure] partial smoke subset; data JSON was written", flush=True)
    print(f"[written] {data_path}", flush=True)


if __name__ == "__main__":
    main()
