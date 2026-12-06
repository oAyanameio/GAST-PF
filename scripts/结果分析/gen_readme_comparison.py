"""Generate the TrajImpute Clean/Easy/Hard comparison table for README.md.

Sources:
  - TrajImpute paper (NeurIPS 2024 D&B): six published baselines, ADE/FDE hard-coded
    from the official README table (minADE/minFDE, 8->12).
  - MoFlow: results_trajimpute_K20_retrain/<scene>/<cond>.json, metrics.ADE_min[-1]
    and FDE_min[-1] (12-frame horizon, K=20).
  - GAST: outputs/formal_gast_seed2024_gpu2/<cond>/GAST_<scene>_<cond>_seed2024_uni/
    eval/*/*/results.json -> results.overall.minADE20/minFDE20.

Missing GAST cells are emitted as `--` so the table can be refreshed as runs finish.
Usage: python scripts/结果分析/gen_readme_comparison.py > /tmp/table.md
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# (display_name, moflow_dir, gast_dir)
SCENES = [("ETH", "eth", "ETH"), ("Hotel", "hotel", "HOTEL"), ("UNV", "univ", "UNIV"),
          ("ZARA1", "zara1", "ZARA1"), ("ZARA2", "zara2", "ZARA2")]
CONDS = [("Clean", "clean"), ("Easy-impute", "easy"), ("Hard-impute", "hard")]

PAPER = {
    "GraphTern": {"ETH": ["0.42/0.58", "0.77/0.74", "0.78/0.77"],
                  "Hotel": ["0.14/0.23", "0.15/0.25", "1.68/1.42"],
                  "UNV": ["0.26/0.45", "0.27/0.47", "0.50/0.51"],
                  "ZARA1": ["0.21/0.37", "0.22/0.38", "0.96/1.25"],
                  "ZARA2": ["0.17/0.29", "0.18/0.30", "0.37/0.44"]},
    "LBEBM-ET": {"ETH": ["0.36/0.53", "0.37/0.55", "0.85/1.07"],
                 "Hotel": ["0.12/0.19", "0.13/0.20", "3.31/4.13"],
                 "UNV": ["0.24/0.43", "0.30/0.51", "0.64/1.01"],
                 "ZARA1": ["0.19/0.33", "0.20/0.35", "0.37/0.60"],
                 "ZARA2": ["0.14/0.24", "0.16/0.27", "0.27/0.43"]},
    "SGCN-ET": {"ETH": ["0.36/0.57", "0.42/0.71", "1.07/1.44"],
                "Hotel": ["0.13/0.21", "0.14/0.23", "3.21/3.92"],
                "UNV": ["0.24/0.43", "0.29/0.51", "0.77/1.21"],
                "ZARA1": ["0.20/0.35", "0.22/0.38", "0.61/0.97"],
                "ZARA2": ["0.15/0.26", "0.17/0.29", "0.41/0.63"]},
    "EQmotion": {"ETH": ["0.40/0.61", "0.46/0.62", "0.47/0.63"],
                 "Hotel": ["0.12/0.18", "0.65/0.68", "0.72/0.74"],
                 "UNV": ["0.23/0.43", "0.37/0.61", "0.39/0.70"],
                 "ZARA1": ["0.18/0.32", "0.27/0.43", "0.28/0.44"],
                 "ZARA2": ["0.13/0.23", "0.36/0.54", "0.37/0.55"]},
    "TUTR": {"ETH": ["0.40/0.61", "0.54/0.73", "1.12/1.53"],
             "Hotel": ["0.11/0.18", "1.31/1.66", "3.36/3.95"],
             "UNV": ["0.23/0.42", "0.31/0.49", "0.59/0.85"],
             "ZARA1": ["0.18/0.34", "0.24/0.41", "0.50/0.77"],
             "ZARA2": ["0.13/0.25", "0.25/0.37", "0.33/0.50"]},
    "GPGraph": {"ETH": ["0.43/0.63", "0.45/0.75", "0.92/0.93"],
                "Hotel": ["0.18/0.30", "0.19/0.31", "1.89/1.70"],
                "UNV": ["0.24/0.42", "0.25/0.44", "0.53/0.50"],
                "ZARA1": ["0.17/0.31", "0.18/0.32", "0.58/0.45"],
                "ZARA2": ["0.15/0.29", "0.29/0.30", "0.36/0.34"]},
}


# MoFlow paper Table 1 (ETH-UCY, leave-one-out, minADE20/minFDE20).
# Source: arXiv:2503.09950v2 Table 1, MoFlow column.
MOFLOW_PAPER_CLEAN = {
    "eth": (0.40, 0.57),
    "hotel": (0.11, 0.17),
    "univ": (0.23, 0.39),
    "zara1": (0.15, 0.26),
    "zara2": (0.12, 0.22),
}


def moflow(scene_l, cond_l):
    """MoFlow on SAITS-imputed histories (impute-then-predict), matching paper Table 3.

    Clean has no missing frames, so imputation is identity: fall back to the
    paper Clean reference via the caller (see Clean handling in main).
    Source: results_trajimpute_impute/pred_retrain/<scene>/<easy|hard>.json
    """
    if cond_l == "clean":
        # Clean = no missing frames; use MoFlow's published ETH-UCY (LOO) numbers
        # from the paper (arXiv:2503.09950v2 Table 1), matching the other
        # paper-reported baselines in this table.
        v = MOFLOW_PAPER_CLEAN.get(scene_l)
        if v is None:
            return "--"
        return f"{v[0]:.2f}/{v[1]:.2f}"
    p = REPO.parent / "MoFlow" / "results_trajimpute_impute" / "pred_retrain" / scene_l / f"{cond_l}.json"
    if not p.exists():
        return "--"
    m = json.loads(p.read_text())["metrics"]
    return f"{m['ADE_min'][-1]:.2f}/{m['FDE_min'][-1]:.2f}"


def gast(scene, cond_l):
    root = REPO / "outputs" / "formal_gast_seed2024_gpu2" / cond_l / f"GAST_{scene}_{cond_l}_seed2024_uni"
    cands = list((root / "eval").rglob("results.json")) if (root / "eval").exists() else []
    if not cands:
        return "--"
    ov = json.loads(cands[0].read_text())["results"]["overall"]
    return f"{ov['minADE20']:.2f}/{ov['minFDE20']:.2f}"


METHODS = list(PAPER) + ["MoFlow", "GAST (ours)"]


def parse_cell(cell):
    """'0.42/0.58' -> (0.42, 0.58); '--' -> None."""
    if not cell or cell == "--":
        return None
    a, f = cell.split("/")
    return float(a), float(f)


def rank_format(pairs):
    """Rank each row by ADE and FDE separately: best -> bold, second -> underline."""
    parsed = [(name, parse_cell(cell)) for name, cell in pairs]
    ades = sorted({v[0] for _, v in parsed if v})
    fdes = sorted({v[1] for _, v in parsed if v})
    best_a = ades[0] if ades else None
    second_a = ades[1] if len(ades) > 1 else None
    best_f = fdes[0] if fdes else None
    second_f = fdes[1] if len(fdes) > 1 else None
    out = []
    for _, v in parsed:
        if v is None:
            out.append("--")
            continue
        a, f = v
        astr = f"{a:.2f}"
        if a == best_a:
            astr = f"**{astr}**"
        elif a == second_a:
            astr = f"<u>{astr}</u>"
        fstr = f"{f:.2f}"
        if f == best_f:
            fstr = f"**{fstr}**"
        elif f == second_f:
            fstr = f"<u>{fstr}</u>"
        out.append(f"{astr}/{fstr}")
    return out
HEAD = "| 场景 | 条件 | " + " | ".join(METHODS) + " |"
SEP = "|---|---|" + "|".join(["---"] * len(METHODS)) + "|"

def main():
    lines = [HEAD, SEP]
    for scene, scene_l, scene_g in SCENES:
        for cond_label, cond_l in CONDS:
            ci = CONDS.index((cond_label, cond_l))
            cells_raw = []
            for meth in METHODS:
                if meth in PAPER:
                    cells_raw.append((meth, PAPER[meth][scene][ci]))
                elif meth == "MoFlow":
                    cells_raw.append((meth, moflow(scene_l, cond_l)))
                else:
                    cells_raw.append((meth, gast(scene_g, cond_l)))
            cells = rank_format(cells_raw)
            lines.append(f"| {scene} | {cond_label} | " + " | ".join(cells) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
