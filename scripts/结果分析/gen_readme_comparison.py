"""Generate the direct result tables for README.md.

Only GAST's verified direct results are emitted. No external paper metrics are
embedded here, so differently conditioned results cannot be mistaken for a
same-protocol comparison.

Usage: python scripts/结果分析/gen_readme_comparison.py > /tmp/table.md
"""
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# (display_name, legacy result key, GAST artifact scene)
SCENES = [("ETH", "ETH", "ETH"), ("Hotel", "Hotel", "HOTEL"), ("UNV", "UNV", "UNIV"),
          ("ZARA1", "zara1", "ZARA1"), ("ZARA2", "zara2", "ZARA2")]
CONDS = [("Clean", "clean"), ("Easy", "easy"), ("Hard", "hard")]
# The 2024 artifacts span older evaluation revisions; use the two complete
# seeds from the current unified revision for the publication-facing table.
GAST_SEEDS = (2025, 2026)
GAST_REVISION = "81e9a9c7d8197f5ebf3fc4f98ba8e56d8cb1be8e"


def gast(scene, cond_l):
    """Return the two-seed mean for GAST."""
    condition = {"clean": "Clean", "easy": "Easy", "hard": "Hard"}[cond_l]
    pairs = []
    for seed in GAST_SEEDS:
        pattern = (
            f"formal_gast_seed{seed}_*/{cond_l}/"
            f"GAST_{scene}_{cond_l}_seed{seed}_uni/eval/*/*/results.json"
        )
        candidates = sorted((REPO / "outputs").glob(pattern))
        if len(candidates) != 1:
            raise RuntimeError(
                f"expected one GAST result for seed={seed}, scene={scene}, "
                f"condition={condition}; found {len(candidates)}"
            )
        result_path = candidates[0]
        payload = json.loads(result_path.read_text())
        meta = payload.get("meta", {})
        overall = payload.get("results", payload).get("overall", {})
        required_meta = {
            "scene": scene,
            "condition": condition,
            "protocol": cond_l,
            "split": "test",
            "seed": seed,
            "K": 20,
            "variant": "GAST",
            "git_revision": GAST_REVISION,
        }
        mismatches = [
            f"{key}={meta.get(key)!r} (expected {value!r})"
            for key, value in required_meta.items()
            if meta.get(key) != value
        ]
        manifest_path = next(
            (parent / "manifest.json" for parent in result_path.parents
             if (parent / "manifest.json").is_file()),
            None,
        )
        if manifest_path is None:
            mismatches.append("manifest missing")
        else:
            manifest = json.loads(manifest_path.read_text())
            required_manifest = {
                "experiment_class": "confirmatory",
                "model_version": "GAST",
                "seed": seed,
                "K": 20,
                "protocol": cond_l,
                "git_revision": GAST_REVISION,
                "trajectory_loss_impl": "best-of-k-coverage-v2",
            }
            mismatches.extend(
                f"manifest.{key}={manifest.get(key)!r} (expected {value!r})"
                for key, value in required_manifest.items()
                if manifest.get(key) != value
            )
        if mismatches:
            raise ValueError(f"invalid GAST artifact {result_path}: {'; '.join(mismatches)}")
        ade = overall.get("minADE20")
        fde = overall.get("minFDE20")
        if ade is None or fde is None:
            raise ValueError(f"missing GAST metrics in {result_path}")
        pairs.append((float(ade), float(fde)))
    return (
        statistics.mean(value[0] for value in pairs),
        statistics.mean(value[1] for value in pairs),
    )


def format_pair(pair, best_ade=None, best_fde=None, digits=4):
    ade, fde = pair
    ade_text = f"{ade:.{digits}f}"
    fde_text = f"{fde:.{digits}f}"
    if best_ade is not None and abs(ade - best_ade) < 1e-12:
        ade_text = f"**{ade_text}**"
    if best_fde is not None and abs(fde - best_fde) < 1e-12:
        fde_text = f"**{fde_text}**"
    return f"{ade_text}/{fde_text}"


def format_delta(value):
    return f"{value:+.1f}%"


def main():
    direct = {}
    for scene, _, scene_g in SCENES:
        for cond_label, cond_l in CONDS:
            direct[(scene, cond_label)] = gast(scene_g, cond_l)

    lines = [
        "## Direct 实验结果",
        "",
        "指标为 minADE20 / minFDE20（米，越低越好）。",
        "",
        "当前表暂只报告 GAST 的 direct 结果，不进行模型间排名。GAST 单元格为 revision `81e9a9c` 下 seed 2025/2026 两次正式实验的逐场景均值；模型直接使用缺失历史和有效性信息，不使用外部插补器。",
        "",
        "| 场景 | 条件 | GAST (direct, 2-seed mean) |",
        "|---|---|---:|",
    ]
    for scene, _, _ in SCENES:
        for cond_label, _ in CONDS:
            lines.append(
                f"| {scene} | {cond_label} | "
                f"{format_pair(direct[(scene, cond_label)])} |"
            )

    lines.extend([
        "",
        "#### 五场景等权平均",
        "",
        "每个场景等权；指标越低越好。",
        "",
    ])
    lines.extend([
        "| 条件 | GAST (2-seed mean) |",
        "|---|---:|",
    ])
    for cond_label, _ in CONDS:
        values = [direct[(scene, cond_label)] for scene, _, _ in SCENES]
        gast_avg = tuple(
            statistics.mean(pair[metric] for pair in values)
            for metric in (0, 1)
        )
        lines.append(
            f"| {cond_label} | {format_pair(gast_avg)} |"
        )

    lines.extend([
        "",
        "**口径说明**",
        "",
        "- Direct 表仅报告 GAST 在 Clean / Easy / Hard 下的结果；Clean 为完整历史参照，Easy/Hard 为 TrajImpute 官方缺失构造模式。",
        "- GAST 使用 revision `81e9a9c` 下 seed 2025/2026 的两种子均值；逐场景和五场景等权均值均从对应 `results.json` 生成。",
        "- 本表由 `scripts/结果分析/gen_readme_comparison.py` 生成，可从 GAST `results.json` 刷新。",
    ])

    print("\n".join(lines))


if __name__ == "__main__":
    main()
