#!/usr/bin/env python3
"""Run the matched Clean-excluded GAST encoder ablation sweep on live GPUs."""
from __future__ import annotations

import fcntl
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/gast_encoder_ablations_20261213"
PYTHON = Path("/home/lbh/.conda/envs/DeMo/bin/python")
RUNNER = REPO / "scripts/训练与评估/run_trajimpute_experiments.py"
EVALUATOR = REPO / "scripts/结果分析/evaluate_trajimpute_direct.py"
SCENES = ["ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2"]
SEEDS = [2024, 2025, 2026]
PROTOCOLS = ["easy", "hard"]
VARIANTS = [
    "GAST-no-interaction-bias",
    "GAST-no-source-filter",
    "GAST-no-state-strength-modulation",
    "GAST-content-only-history-aggregation",
]
EXPECTED_FLAGS = {
    "GAST-no-interaction-bias": "use_interaction_bias",
    "GAST-no-source-filter": "use_source_filter",
    "GAST-no-state-strength-modulation": "use_observation_prior_strength_modulation",
    "GAST-content-only-history-aggregation": "use_observation_prior_strength_history_aggregation",
}
# GPU 2 sharing is explicitly authorized. GPUs 0/1 are used only when near-idle.
GPU_POLICY = {0: "idle-only", 1: "idle-only", 2: "authorized-shared"}
IDLE_MAX_USED_MIB = 22000
IDLE_MAX_UTIL = 35
SHARED_MIN_FREE_MIB = 8000
MAX_WORKERS_PER_GPU = 1
POLL_SECONDS = 60
STOP_REQUESTED = False


def request_stop(_signum, _frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def source_files():
    paths = [REPO / "train.py", RUNNER, EVALUATOR]
    for folder in (REPO / "src", REPO / "conf"):
        paths.extend(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return sorted(set(paths))


def source_hashes():
    return {
        p.relative_to(REPO).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files()
    }


def capture_provenance():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / ".scheduler.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another sweep scheduler owns {OUT}")

    hashes = source_hashes()
    snapshot = OUT / "code_snapshot"
    snapshot.mkdir(exist_ok=True)
    for folder in ("src", "conf"):
        dst = snapshot / folder
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(REPO / folder, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path in (REPO / "train.py", RUNNER, EVALUATOR):
        dst = snapshot / path.relative_to(REPO)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)

    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    status = subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True)
    manifest = {
        "created": now(),
        "git_revision": revision,
        "working_tree_status": status.splitlines(),
        "source_hashes": hashes,
        "protocols": PROTOCOLS,
        "variants": VARIANTS,
        "variant_single_disabled_flag": EXPECTED_FLAGS,
        "scenes": SCENES,
        "seeds": SEEDS,
        "epochs": 100,
        "batch_size": 64,
        "K": 20,
        "precision": "bf16",
        "monitor": "val_new_minFDE20",
        "metrics": ["minADE20", "minFDE20"],
        "task_count": len(PROTOCOLS) * len(VARIANTS) * len(SEEDS) * len(SCENES),
        "gpu_policy": GPU_POLICY,
    }
    (OUT / "source_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (OUT / "NOTES.md").write_text(
        "# GAST Encoder Ablation Sweep\n\n"
        f"- Created: {manifest['created']}\n"
        f"- Git HEAD: `{revision}`; runs use the captured source tree in each cell's `train/src` and this root's `code_snapshot/`.\n"
        "- Working-tree changes are listed in `source_manifest.json`; every launch rechecks hashes of `src/`, `conf/`, `train.py`, runner, and evaluator.\n"
        "- Protocols: separate official `easy` and `hard`; no Clean or Mixed cells.\n"
        "- Variants: four encoder-only single-switch ablations; full decoder retained.\n"
        "- Grid: 2 conditions x 4 variants x 3 paired seeds x 5 scenes = 120 full 100-epoch cells.\n"
        "- GPU 2 sharing is authorized; GPUs 0/1 are assigned only below the idle thresholds recorded in the source manifest.\n"
        "- A cell is complete only with matching manifest, checkpoint, and nonempty full-test `results.json`; smoke outputs are under `diagnostics/` and excluded.\n"
    )
    return lock, hashes


def gpu_state():
    cmd = ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]
    text = subprocess.check_output(cmd, text=True)
    result = {}
    for row in text.splitlines():
        idx, used, total, util = [int(part.strip()) for part in row.split(",")]
        result[idx] = {"used": used, "total": total, "util": util}
    return result


def task_list():
    tasks = []
    # Keep all paired seeds for each condition together; each scene is an independent cell.
    for seed in SEEDS:
        for protocol in PROTOCOLS:
            for variant in VARIANTS:
                for scene in SCENES:
                    cell_root = OUT / variant / protocol / f"seed{seed}" / scene
                    tasks.append({
                        "seed": seed,
                        "protocol": protocol,
                        "variant": variant,
                        "scene": scene,
                        "output_root": cell_root,
                    })
    return tasks


def result_path(task):
    condition = "Easy" if task["protocol"] == "easy" else "Hard"
    variant, scene, seed = task["variant"], task["scene"], task["seed"]
    run = task["output_root"] / f"{variant}_{scene}_{task['protocol']}_seed{seed}_uni"
    return run, run / "manifest.json", run / "eval" / condition / f"{scene}_{condition}_test_{variant}_seed{seed}_ckpt" / "results.json"


def valid_complete(task):
    run, mp, rp = result_path(task)
    if not mp.is_file() or not rp.is_file():
        return False
    try:
        manifest = json.loads(mp.read_text())
        result = json.loads(rp.read_text())
        meta = result.get("meta", {})
        metrics = result.get("results", {}).get("overall", {})
        expected_condition = "Easy" if task["protocol"] == "easy" else "Hard"
        return (
            manifest.get("protocol") == task["protocol"]
            and manifest.get("condition") == expected_condition
            and manifest.get("model_version") == task["variant"]
            and manifest.get("scene") == task["scene"]
            and manifest.get("seed") == task["seed"]
            and manifest.get("K") == 20
            and manifest.get("epochs") == 100
            and manifest.get("batch_size") == 64
            and manifest.get("monitor") == "val_new_minFDE20"
            and meta.get("protocol") == task["protocol"]
            and meta.get("condition") == expected_condition
            and meta.get("variant") == task["variant"]
            and meta.get("scene") == task["scene"]
            and meta.get("seed") == task["seed"]
            and meta.get("K") == 20
            and not meta.get("untrained_smoke", False)
            and int(meta.get("n_samples_kept", 0)) > 0
            and all(key in metrics for key in ("minADE20", "minFDE20"))
            and rp.stat().st_size > 100
        )
    except (OSError, ValueError, TypeError):
        return False


def append_event(event):
    with (OUT / "scheduler.jsonl").open("a") as f:
        f.write(json.dumps({"time": now(), **event}, ensure_ascii=False) + "\n")
        f.flush()


def current_hashes_match(expected):
    actual = source_hashes()
    if actual == expected:
        return True
    changed = sorted(k for k in set(actual) | set(expected) if actual.get(k) != expected.get(k))
    append_event({"event": "source_drift_stop", "changed_files": changed})
    return False


def eligible_gpus(state, idle_streak):
    available = []
    for gpu in sorted(GPU_POLICY):
        data = state.get(gpu)
        if not data:
            continue
        if gpu == 2:
            if data["total"] - data["used"] >= SHARED_MIN_FREE_MIB:
                available.append(gpu)
        elif data["used"] <= IDLE_MAX_USED_MIB and data["util"] <= IDLE_MAX_UTIL and idle_streak[gpu] >= 2:
            available.append(gpu)
    return available


def build_env():
    env = os.environ.copy()
    env.update({
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": ".",
        "LD_LIBRARY_PATH": "/home/lbh/.conda/envs/DeMo/lib:" + env.get("LD_LIBRARY_PATH", ""),
        "GRAD_LOG_EVERY_N_STEPS": "0",
    })
    return env


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    options = parser.parse_args()
    if options.dry_run:
        tasks = task_list()
        counts = {}
        for task in tasks:
            key = (task["variant"], task["protocol"], task["seed"])
            counts[key] = counts.get(key, 0) + 1
        print(json.dumps({
            "task_count": len(tasks),
            "per_variant_protocol_seed": {"/".join(map(str, k)): v for k, v in counts.items()},
            "gpu_policy": GPU_POLICY,
            "already_complete": sum(valid_complete(t) for t in tasks),
        }, indent=2))
        return

    lock, expected_hashes = capture_provenance()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    tasks = task_list()
    completed = 0
    for task in tasks:
        if valid_complete(task):
            completed += 1
    append_event({"event": "scheduler_start", "expected_cells": len(tasks), "already_complete": completed})

    pending = [task for task in tasks if not valid_complete(task)]
    active = {}
    failed = []
    idle_streak = {0: 0, 1: 0}
    while (pending or active) and not STOP_REQUESTED:
        state = gpu_state()
        for gpu in idle_streak:
            cur = state.get(gpu, {})
            if cur and cur["used"] <= IDLE_MAX_USED_MIB and cur["util"] <= IDLE_MAX_UTIL:
                idle_streak[gpu] += 1
            else:
                idle_streak[gpu] = 0

        for gpu, item in list(active.items()):
            proc = item["proc"]
            rc = proc.poll()
            if rc is None:
                continue
            task = item["task"]
            ok = rc == 0 and valid_complete(task)
            append_event({
                "event": "cell_end",
                "gpu": gpu,
                "return_code": rc,
                "complete": ok,
                "task": {k: str(v) if isinstance(v, Path) else v for k, v in task.items()},
                "log": str(item["log"]),
            })
            if not ok:
                failed.append({
                    "task": {k: str(v) if isinstance(v, Path) else v for k, v in task.items()},
                    "return_code": rc,
                    "log": str(item["log"]),
                })
            del active[gpu]

        if pending and not failed and current_hashes_match(expected_hashes):
            for gpu in eligible_gpus(state, idle_streak):
                if gpu in active or not pending:
                    continue
                task = pending.pop(0)
                if valid_complete(task):
                    completed += 1
                    append_event({"event": "cell_reused", "task": {k: str(v) if isinstance(v, Path) else v for k, v in task.items()}})
                    continue
                task["output_root"].mkdir(parents=True, exist_ok=True)
                log = OUT / "logs" / task["protocol"] / task["variant"] / f"seed{task['seed']}" / f"{task['scene']}_gpu{gpu}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                args = [
                    str(PYTHON), "-u", str(RUNNER),
                    "--protocol", task["protocol"],
                    "--variant", task["variant"],
                    "--scenes", task["scene"],
                    "--seed", str(task["seed"]),
                    "--gpu", str(gpu),
                    "--batch-size", "64",
                    "--num-workers", "4",
                    "--epochs", "100",
                    "--max-train-retries", "6",
                    "--output-root", str(task["output_root"]),
                ]
                with log.open("ab", buffering=0) as handle:
                    proc = subprocess.Popen(args, cwd=REPO, env=build_env(), stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                active[gpu] = {"proc": proc, "task": task, "log": log}
                append_event({
                    "event": "cell_start",
                    "gpu": gpu,
                    "pid": proc.pid,
                    "task": {k: str(v) if isinstance(v, Path) else v for k, v in task.items()},
                    "log": str(log),
                })
                print(f"START gpu={gpu} pid={proc.pid} {task['variant']} {task['protocol']} seed={task['seed']} scene={task['scene']}", flush=True)

        if pending and not active and failed:
            print(f"HALT after failed cells={len(failed)}; queued={len(pending)}", flush=True)
            break
        if pending and not active:
            if not current_hashes_match(expected_hashes):
                print("source drift detected; stopped before launching remaining cells", flush=True)
                break
            print(f"WAIT queued={len(pending)} gpu_state={state}", flush=True)
        time.sleep(POLL_SECONDS)

    if STOP_REQUESTED:
        append_event({"event": "shutdown_requested", "active_gpus": sorted(active)})
        for gpu, item in active.items():
            try:
                os.killpg(item["proc"].pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for item in active.values():
            try:
                item["proc"].wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(item["proc"].pid, signal.SIGKILL)
                item["proc"].wait()

    final = {
        "expected": len(tasks),
        "completed_at_start": completed,
        "remaining_not_started": len(pending),
        "active_at_exit": list(active),
        "failed_cells": failed,
    }
    append_event({"event": "scheduler_exit", **final})
    print(json.dumps(final, ensure_ascii=False), flush=True)
    lock.close()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
