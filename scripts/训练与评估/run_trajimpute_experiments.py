"""Clean/Easy/Hard direct prediction experiment runner.

正式条件：
- `Clean` 使用 raw ETH/UCY scene pkl 的 canonical LOO 组合；
- `Easy` 与 `Hard` 分别使用官方 TrajImpute release；
- 每个场景从头训练，不使用零样本 checkpoint；
- 训练输出、验证选点和测试评估统一使用 K=20；
- 每个实验写入独立 manifest，拒绝把不同数据源混为同一协议；
  - variant -> 模型开关固定映射；
- 失败时保留完整 traceback 到 runner.log。

用法：
  PYTHONNOUSERSITE=1 PYTHONPATH=. python scripts/训练与评估/run_trajimpute_experiments.py \
      --protocol easy --variant MAST \
      --scenes ETH HOTEL UNIV ZARA1 ZARA2 \
      --seed 2024 --gpu 2 --output-root outputs/mast_conditions_easy
"""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import traceback
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.model.trajectory_loss import TRAJECTORY_LOSS_IMPL  # noqa: E402
PY = sys.executable
CONFIG_NAME = "config_missing_aware_trajimpute"
EVAl_SCRIPT = REPO / "scripts/结果分析/evaluate_trajimpute_direct.py"

SCENES = ["ETH", "HOTEL", "UNIV", "ZARA1", "ZARA2"]
DIRECT_NUM_MODES = 20
DEFAULT_PROTOCOL = "clean"
DEFAULT_VARIANT = "MAST"
TRAJIMPUTE_ROOT = "/home/lbh/TrajImpute/dataset/TrajImpute"
CLEAN_ROOT = "/home/lbh/datasets/trajectory_prediction/eth_ucy/original"
OPTIMIZER_POLICY = "adamw_complete_module_local_v1"
_LEGACY_VARIANT_ALIASES = {
    "GAST": "MAST",
    "GAST-no-interaction-bias": "MAST-no-interaction-bias",
    "GAST-no-source-filter": "MAST-no-source-filter",
    "GAST-no-state-strength-modulation": "MAST-no-state-strength-modulation",
    "GAST-content-only-history-aggregation": "MAST-content-only-history-aggregation",
    "GAST-content-only-readout": "MAST-content-only-history-aggregation",
}

# Encoder ablations change one switch; the MAST decoder stays fully enabled.
_MAST_BASE = {
    "encoder_depth": 4,
    "interaction_operator": "max",
    "others_loss_weight": 0.1,
    "use_interaction_bias": True,
    "use_source_filter": True,
    "use_observation_prior_strength_modulation": True,
    "use_observation_prior_strength_history_aggregation": True,
    "use_goal_guidance": True,
    "use_last_valid_anchor": True,
}
VARIANTS = {
    "MAST": dict(_MAST_BASE),
    "MAST-no-interaction-bias": {**_MAST_BASE, "use_interaction_bias": False},
    "MAST-no-source-filter": {**_MAST_BASE, "use_source_filter": False},
    "MAST-no-state-strength-modulation": {
        **_MAST_BASE, "use_observation_prior_strength_modulation": False
    },
    "MAST-content-only-history-aggregation": {
        **_MAST_BASE, "use_observation_prior_strength_history_aggregation": False
    },
}

PROTOCOLS = {
    "clean": {
        "dataset": "ethucy-clean-loo",
        "condition": "Clean",
        "difficulty": "Clean",
        "data_root": CLEAN_ROOT,
        "config_name": "config_clean",
        "test_difficulties": ["Clean"],
        "suffix": "_clean",
    },
    "easy": {
        "dataset": "TrajImpute",
        "condition": "Easy",
        "difficulty": "Easy",
        "data_root": TRAJIMPUTE_ROOT,
        "config_name": CONFIG_NAME,
        "train_difficulties": ["Easy"],
        "val_difficulties": ["Easy"],
        "test_difficulties": ["Easy"],
        "train_sampling_scheme": "natural",
        "suffix": "_easy",
        "scene_suffix": "-M",
        "scene_prefix": "",
    },
    "hard": {
        "dataset": "TrajImpute",
        "condition": "Hard",
        "difficulty": "Hard",
        "data_root": TRAJIMPUTE_ROOT,
        "config_name": CONFIG_NAME,
        "train_difficulties": ["Hard"],
        "val_difficulties": ["Hard"],
        "test_difficulties": ["Hard"],
        "train_sampling_scheme": "natural",
        "suffix": "_hard",
        "scene_suffix": "-M",
        "scene_prefix": "",
    },
}

RESUME_CONTRACT_VERSION = 5
RESUME_CONTRACT_FIELDS = (
    "protocol", "condition", "dataset", "task", "data_root", "files",
    "source_provenance", "scene", "model_version",
    "model_config", "seed", "batch_size",
    "epochs", "precision", "lr", "weight_decay", "optimizer_policy",
    "train_sampling_scheme", "train_sampling_seed", "monitor", "K",
    "initialization_checkpoint", "git_revision",
    "trajectory_loss_impl", "runner_contract_version", "optimizer_signature",
)


def resolve_scenes(scenes):
    if scenes:
        return list(scenes)
    return list(SCENES)


def checkpoint_monitor(num_modes):
    if num_modes != DIRECT_NUM_MODES:
        raise ValueError(f"formal MAST conditions require K={DIRECT_NUM_MODES}")
    return f"val_new_minFDE{num_modes}"


def protocol_source_paths(data_root, protocol_cfg, scene, split):
    """Return the exact source pickle(s) consumed for one condition/split."""
    if scene not in SCENES:
        raise ValueError(f"unknown scene {scene!r}; expected one of {SCENES}")
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split {split!r}")
    root = Path(data_root).expanduser().resolve()
    if protocol_cfg["dataset"] == "ethucy-clean-loo":
        sources = (scene,) if split == "test" else tuple(
            item for item in SCENES if item != scene
        )
        return [
            root / item.lower() / f"{item.lower()}_{split}.pkl"
            for item in sources
        ]
    source_scene = f"{scene}{protocol_cfg.get('scene_suffix', '')}"
    return [
        root / source_scene / protocol_cfg["difficulty"] / f"data_{split}.pkl"
    ]


def source_file_record(path, data_root):
    """Hash one consumed pickle and record its focal-row count."""
    path = Path(path).resolve()
    root = Path(data_root).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"experiment source file not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    key = "traj" if "traj" in payload else "obs_traj"
    if key not in payload:
        raise ValueError(f"{path}: no trajectory array for focal-row count")
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": digest.hexdigest(),
        "size_bytes": path.stat().st_size,
        "focal_rows": int(payload[key].shape[0]),
    }


def build_source_provenance(data_root, protocol_cfg, scenes):
    records = {}
    relative_files = {}
    for scene in scenes:
        records[scene] = {}
        relative_files[scene] = {}
        for split in ("train", "val", "test"):
            paths = protocol_source_paths(data_root, protocol_cfg, scene, split)
            scene_records = [source_file_record(path, data_root) for path in paths]
            records[scene][split] = scene_records
            relative_files[scene][split] = [item["path"] for item in scene_records]
    return relative_files, records


def make_resume_contract(manifest):
    return {key: manifest.get(key) for key in RESUME_CONTRACT_FIELDS} | {
        "contract_version": RESUME_CONTRACT_VERSION,
    }


def _canonical_observation_prior_name(name):
    return (
        name.replace(
            ".state_strength_decay_logit",
            ".observation_prior_strength_decay_logit",
        )
        .replace(
            ".state_strength_aggregation.",
            ".observation_prior_strength_aggregation.",
        )
        .replace(
            ".observation_prior_strength_aggregation.history_readout.",
            ".observation_prior_strength_aggregation.history_aggregation.",
        )
    )


def _normalize_observation_prior_contract(contract):
    """Normalize only fields renamed from state strength to observation prior."""
    normalized = dict(contract)
    if normalized.get("model_version") in _LEGACY_VARIANT_ALIASES:
        normalized["model_version"] = _LEGACY_VARIANT_ALIASES[
            normalized["model_version"]
        ]

    model_config = normalized.get("model_config")
    if isinstance(model_config, dict):
        model_config = dict(model_config)
        for old_key, new_key in (
            (
                "use_state_strength_modulation",
                "use_observation_prior_strength_modulation",
            ),
            (
                "use_state_strength_readout",
                "use_observation_prior_strength_history_aggregation",
            ),
            (
                "use_observation_prior_strength_readout",
                "use_observation_prior_strength_history_aggregation",
            ),
        ):
            if old_key in model_config and new_key not in model_config:
                model_config[new_key] = model_config[old_key]
            model_config.pop(old_key, None)
        normalized["model_config"] = model_config

    signature = normalized.get("optimizer_signature")
    if isinstance(signature, list):
        normalized["optimizer_signature"] = [
            {
                **group,
                "parameters": [
                    {
                        **parameter,
                        "name": _canonical_observation_prior_name(
                            parameter["name"]
                        ),
                    }
                    for parameter in group.get("parameters", [])
                ],
            }
            for group in signature
        ]
    return normalized


def validate_resume_manifest(existing, expected):
    old_contract = existing.get("resume_contract")
    expected_contract = expected.get("resume_contract")
    if not isinstance(old_contract, dict) or not isinstance(expected_contract, dict):
        raise RuntimeError("resume contract mismatch: legacy manifest has no versioned contract")
    old_contract = _normalize_observation_prior_contract(old_contract)
    expected_contract = _normalize_observation_prior_contract(expected_contract)
    mismatches = [
        key for key in sorted(set(old_contract) | set(expected_contract))
        if old_contract.get(key) != expected_contract.get(key)
    ]
    if mismatches:
        raise RuntimeError(
            "resume contract mismatch for " + ", ".join(mismatches)
            + "; use a new output root instead of mixing experiment artifacts"
        )


def validate_optimizer_state_shapes(optimizer_state, signature):
    """Check stored optimizer group order, decay policy and moment tensor shapes."""
    groups = optimizer_state.get("param_groups", [])
    states = optimizer_state.get("state", {})
    if len(groups) != len(signature):
        raise RuntimeError("optimizer state shape mismatch: parameter-group count differs")
    for group_index, (group, expected) in enumerate(zip(groups, signature)):
        params = group.get("params", [])
        entries = expected.get("parameters", [])
        if len(params) != len(entries):
            raise RuntimeError(
                f"optimizer state shape mismatch: group {group_index} parameter count differs"
            )
        if abs(float(group.get("weight_decay", 0.0)) - float(expected["weight_decay"])) > 1e-12:
            raise RuntimeError(
                f"optimizer state shape mismatch: group {group_index} weight_decay differs"
            )
        for param_id, parameter in zip(params, entries):
            state = states.get(param_id, states.get(str(param_id)))
            if state is None:
                continue
            expected_shape = tuple(parameter["shape"])
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = state.get(key)
                if value is not None and tuple(value.shape) != expected_shape:
                    raise RuntimeError(
                        "optimizer state shape mismatch: "
                        f"{parameter['name']} {key} {tuple(value.shape)} != {expected_shape}"
                    )


def expected_optimizer_signature(manifest):
    """Instantiate the configured model and return actual optimizer parameter order."""
    from src.model.forecasting_module import ForecastingLightningModule

    model_config = dict(manifest["model_config"])
    model_config["type"] = "TrajectoryForecaster"
    module = ForecastingLightningModule(
        model=model_config,
        lr=manifest["lr"],
        weight_decay=manifest["weight_decay"],
        epochs=manifest["epochs"],
        warmup_epochs=5,
    )
    optimizers, _ = module.configure_optimizers()
    optimizer = optimizers[0]
    name_by_id = {id(parameter): name for name, parameter in module.named_parameters()}
    signature = []
    for group in optimizer.param_groups:
        signature.append({
            "weight_decay": float(group["weight_decay"]),
            "parameters": [
                {"name": name_by_id[id(parameter)], "shape": list(parameter.shape)}
                for parameter in group["params"]
            ],
        })
    return signature


def validate_resume_checkpoint(checkpoint_path, expected_manifest, expected_signature):
    import torch

    with Path(checkpoint_path).open("rb") as handle:
        try:
            payload = torch.load(handle, map_location="cpu", weights_only=False)
        except TypeError:
            handle.seek(0)
            payload = torch.load(handle, map_location="cpu")
    checkpoint_contract = payload.get("trajgap_run_contract")
    expected_contract = expected_manifest.get("resume_contract")
    if (
        not isinstance(checkpoint_contract, dict)
        or not isinstance(expected_contract, dict)
        or _normalize_observation_prior_contract(checkpoint_contract)
        != _normalize_observation_prior_contract(expected_contract)
    ):
        raise RuntimeError("resume contract mismatch in checkpoint metadata")
    checkpoint_signature = payload.get("trajgap_optimizer_signature")
    normalized_signature = [
        {
            **group,
            "parameters": [
                {
                    **parameter,
                    "name": _canonical_observation_prior_name(parameter["name"]),
                }
                for parameter in group.get("parameters", [])
            ],
        }
        for group in checkpoint_signature
    ] if isinstance(checkpoint_signature, list) else None
    if normalized_signature != expected_signature:
        raise RuntimeError("resume contract mismatch: optimizer parameter names/order/shapes differ")
    state_dict = payload.get("state_dict", {})
    canonical_state_dict = {}
    for key, value in state_dict.items():
        canonical_key = _canonical_observation_prior_name(key)
        if canonical_key not in canonical_state_dict or canonical_key == key:
            canonical_state_dict[canonical_key] = value
    for group in expected_signature:
        for parameter in group["parameters"]:
            key = parameter["name"]
            tensor = canonical_state_dict.get(key)
            if tensor is None or list(tensor.shape) != parameter["shape"]:
                raise RuntimeError(f"resume contract mismatch: model parameter shape differs for {key}")
    optimizer_states = payload.get("optimizer_states") or []
    if len(optimizer_states) != 1:
        raise RuntimeError("resume contract mismatch: expected exactly one optimizer state")
    validate_optimizer_state_shapes(optimizer_states[0], expected_signature)
    return payload


@contextmanager
def output_directory_lock(run_dir):
    """Acquire an exclusive non-blocking lock for one experiment output directory."""
    run_dir = Path(run_dir)
    lock_path = run_dir.parent / f".{run_dir.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"output directory already locked: {run_dir}") from error
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _model_config(args):
    config = {
        "embed_dim": 128, "future_steps": 12, "num_heads": 8,
        "mlp_ratio": 4.0, "qkv_bias": False, "drop_path": 0.2,
        "num_modes": args.K, "dt": 0.4,
        "obs_len": 8,
        "encoder_depth": 4,
        "interaction_operator": "max",
        "others_loss_weight": 0.1,
    }
    config.update(VARIANTS[args.variant])
    return config


def get_git_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def env_info():
    import torch
    return {
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def validate_paired_init(checkpoint, seed, num_modes):
    """Validate the stage-0 initialization artifact against the run contract."""
    import torch

    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError(f"paired initialization checkpoint not found: {checkpoint}")
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu")
    meta = payload.get("meta", {})
    if meta.get("initialization_only") is not True:
        raise ValueError("paired init must be a stage-0 initialization-only checkpoint")
    if int(meta.get("seed", -1)) != seed:
        raise ValueError("paired init seed must match --seed")
    if int(meta.get("num_modes", -1)) != num_modes:
        raise ValueError("paired init K must match --K")


def latest_valid_resume_checkpoint(checkpoint_dir, expected_manifest=None,
                                   expected_signature=None):
    """Return the furthest checkpoint that passes the full resume preflight."""
    import torch

    checkpoint_dir = Path(checkpoint_dir)
    candidates = sorted(
        checkpoint_dir.glob("last*.ckpt"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    valid = []
    failures = []
    for path in candidates:
        try:
            try:
                payload = torch.load(path, map_location="cpu", weights_only=False)
            except TypeError:
                payload = torch.load(path, map_location="cpu")
            state_dict = payload.get("state_dict")
            optimizer_states = payload.get("optimizer_states")
            if not isinstance(state_dict, dict) or not state_dict:
                raise ValueError("missing/non-dict state_dict")
            if not isinstance(optimizer_states, list) or not optimizer_states:
                raise ValueError("missing optimizer state; refusing weights-only resume")
            if (expected_manifest is None) != (expected_signature is None):
                raise ValueError("resume preflight requires both manifest and optimizer signature")
            if expected_manifest is not None:
                validate_resume_checkpoint(path, expected_manifest, expected_signature)
            epoch = int(payload.get("epoch", -1))
            global_step = int(payload.get("global_step", -1))
            if epoch < 0 or global_step < 0:
                raise ValueError("missing epoch/global_step metadata")
            valid.append((global_step, epoch, path.stat().st_mtime_ns,
                          path.name, path))
            del payload
        except Exception as error:
            failures.append(f"{path.name}: {error}")

    if not valid and failures:
        raise RuntimeError(
            f"No valid resumable checkpoint in {checkpoint_dir}: "
            + "; ".join(failures)
        )
    if not valid:
        return None
    return max(valid)[-1]


def rebase_checkpoint_callback_paths(checkpoint_path, checkpoint_dir):
    """Rebase stale ModelCheckpoint paths in a copy, never the source checkpoint."""
    import torch

    checkpoint_path = Path(checkpoint_path)
    checkpoint_dir = Path(checkpoint_dir)
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint_path, map_location="cpu")

    changed = 0
    checkpoint_dir = checkpoint_dir.resolve()

    def rebase_checkpoint(value):
        nonlocal changed
        if not isinstance(value, str) or not value:
            return ""
        current_path = checkpoint_dir / Path(value).name
        if current_path.is_file():
            resolved = str(current_path.resolve())
            if resolved != value:
                changed += 1
            return resolved
        changed += 1
        return ""

    for callback_state in payload.get("callbacks", {}).values():
        if not isinstance(callback_state, dict):
            continue
        if "dirpath" in callback_state:
            new_dir = str(checkpoint_dir)
            if callback_state["dirpath"] != new_dir:
                callback_state["dirpath"] = new_dir
                changed += 1
        for key in ("best_model_path", "last_model_path", "kth_best_model_path"):
            if key in callback_state:
                callback_state[key] = rebase_checkpoint(callback_state[key])
        best_k_models = callback_state.get("best_k_models")
        if isinstance(best_k_models, dict):
            rebased_models = {}
            for path, score in best_k_models.items():
                rebased = rebase_checkpoint(path)
                if rebased:
                    rebased_models[rebased] = score
            callback_state["best_k_models"] = rebased_models

    if not changed:
        return checkpoint_path

    step = int(payload.get("global_step", 0))
    rebased_path = checkpoint_dir / f"last-resume-{step}.ckpt"
    temporary_path = rebased_path.with_suffix(".tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(rebased_path)
    print(
        f"[resume-rebase] {checkpoint_path.name} -> {rebased_path.name} "
        f"({changed} callback paths)",
        flush=True,
    )
    return rebased_path


def eval_result_dir(output_root, scene, difficulty, variant, seed):
    return Path(output_root) / f"{scene}_{difficulty}_test_{variant}_seed{seed}_ckpt"


def prepare_eval_output(output_root, scene, difficulty, variant, seed):
    """Idempotent evaluation output: reuse a valid result, clear only invalid partials.

    Returns the existing valid payload when the cell is already evaluated, else
    removes that cell's incomplete directory and returns None so the caller can
    re-run the evaluator without tripping its overwrite guard.
    """
    result_dir = eval_result_dir(output_root, scene, difficulty, variant, seed)
    result_path = result_dir / "results.json"
    if result_path.is_file():
        try:
            payload = json.loads(result_path.read_text())
        except Exception:
            payload = None
        if payload is not None and payload.get("results", {}).get("overall", {}).get("n"):
            return payload
    if result_dir.exists():
        shutil.rmtree(result_dir)
    return None


def select_best_checkpoint(train_dir, monitor):
    """按验证集 monitor 选择 checkpoint，禁止用最后 epoch 代替选点。"""
    train_dir = Path(train_dir)
    metrics_files = sorted((train_dir / "logs").glob("version_*/metrics.csv"))
    if not metrics_files:
        raise RuntimeError(f"未找到 metrics.csv: {train_dir / 'logs'}")

    best = None
    for metrics_file in metrics_files:
        with metrics_file.open() as handle:
            for row in csv.DictReader(handle):
                value = row.get(monitor)
                epoch = row.get("epoch")
                if value in (None, "") or epoch in (None, ""):
                    continue
                candidate = (int(float(epoch)), float(value))
                if best is None or candidate[1] < best[1]:
                    best = candidate
    if best is None:
        raise RuntimeError(f"metrics.csv 没有指标 {monitor}: {train_dir}")

    best_epoch, best_value = best
    exact = train_dir / "checkpoints" / f"epoch={best_epoch}.ckpt"
    candidates = [exact] if exact.exists() else sorted(
        (train_dir / "checkpoints").glob(f"epoch={best_epoch}*.ckpt")
    )
    if not candidates:
        raise RuntimeError(
            f"最佳 epoch={best_epoch} 的 checkpoint 不存在: "
            f"{train_dir / 'checkpoints'}"
        )
    return best_epoch, best_value, str(candidates[0])


def build_manifest(args, protocol_cfg):
    data_root = Path(args.data_root)
    is_clean = protocol_cfg["dataset"] == "ethucy-clean-loo"
    train_difficulties = protocol_cfg.get("train_difficulties", [protocol_cfg["difficulty"]])
    val_difficulties = protocol_cfg.get("val_difficulties", [protocol_cfg["difficulty"]])
    test_difficulties = protocol_cfg.get("test_difficulties", [protocol_cfg["difficulty"]])

    files, source_provenance = build_source_provenance(
        data_root, protocol_cfg, args.scenes
    )

    manifest = {
        "protocol": args.protocol,
        "condition": protocol_cfg["condition"],
        "dataset": protocol_cfg["dataset"],
        "task": "direct_prediction",
        "source_provenance": source_provenance,
        "data_source": {
            "type": "canonical_ethucy_raw_pkl_loo" if is_clean else "official_trajimpute_release",
            "root": str(data_root),
            "difficulty": protocol_cfg["difficulty"],
            "train_difficulties": train_difficulties,
            "val_difficulties": val_difficulties,
            "test_difficulties": test_difficulties,
            "train_sampling_scheme": protocol_cfg.get("train_sampling_scheme", "natural"),
            "train_sampling_seed": args.train_sampling_seed,
            "direct_prediction": True,
            "imputation": False,
            "source_kind": "raw_ethucy_scene_pkl_loo" if is_clean else "official_trajimpute_pkl",
        },
        "data_root": str(data_root),
        "scenes": args.scenes,
        "files": files,
        "git_revision": get_git_revision(),
        "trajectory_loss_impl": TRAJECTORY_LOSS_IMPL,
        "python": sys.executable,
        "env": env_info(),
        "model_version": args.variant,
        "model_config": _model_config(args),
        "scene_partition": bool(getattr(args, "allow_scene_partition", False)),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "precision": args.precision,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "optimizer_policy": OPTIMIZER_POLICY,
        "train_sampling_scheme": protocol_cfg.get("train_sampling_scheme", "natural"),
        "train_sampling_seed": args.train_sampling_seed,
        "sampling_definition": {
            "natural": "condition-specific source samples concatenated and shuffled",
        },
        "monitor": checkpoint_monitor(args.K),
        "K": args.K,
        "initialization_checkpoint": args.init_checkpoint,
        "training_mode": "retrain_condition_specific",
        "zero_missing_only": False,
        "gpu": args.gpu,
        "started": datetime.now().isoformat(timespec="seconds"),
        "experiment_class": "smoke" if args.smoke else (
            "screening" if args.screening else "confirmatory"),
        "output_root": str(args.output_root),
        "command": " ".join(sys.argv),
        "runner_contract_version": RESUME_CONTRACT_VERSION,
    }
    manifest["optimizer_signature"] = expected_optimizer_signature(manifest)
    manifest["resume_contract"] = make_resume_contract(manifest)
    return manifest


def scene_manifest(manifest, scene):
    result = dict(manifest)
    result["scene"] = scene
    result["scenes"] = [scene]
    result["files"] = {scene: manifest["files"][scene]}
    result["source_provenance"] = {
        scene: manifest["source_provenance"][scene]
    }
    result["resume_contract"] = make_resume_contract(result)
    return result



def sh(cmd, log_path, env=None):
    pretty = " ".join(str(c) for c in cmd)
    print("+", pretty, flush=True)
    with open(log_path, "a") as f:
        f.write(f"\n$ {pretty}\n")
        p = subprocess.Popen([str(c) for c in cmd], stdout=f,
                             stderr=subprocess.STDOUT, cwd=REPO, env=env)
        rc = p.wait()
    return rc


def _run_one_scene_locked(args, scene, protocol_cfg, manifest, gpu_env):
    if protocol_cfg["dataset"] not in {"TrajImpute", "ethucy-clean-loo"}:
        raise ValueError("unsupported experiment dataset")
    tag = f"{args.variant}_{scene}_{args.protocol}_seed{args.seed}"
    tag += "_uni"
    run_dir = Path(args.output_root) / tag
    checkpoints_dir = run_dir / "train" / "checkpoints"
    _manifest = run_dir / "manifest.json"
    expected_manifest = scene_manifest(manifest, scene)
    optimizer_signature = manifest["optimizer_signature"]

    if run_dir.exists():
        if not _manifest.is_file():
            raise RuntimeError(
                f"resume contract mismatch: existing run has no manifest: {run_dir}; "
                "use a new output root"
            )
        existing_manifest = json.loads(_manifest.read_text())
        validate_resume_manifest(existing_manifest, expected_manifest)
        resume_checkpoint = latest_valid_resume_checkpoint(
            checkpoints_dir, expected_manifest, optimizer_signature
        )
        if resume_checkpoint is None:
            raise RuntimeError(
                f"existing run has no checkpoint passing contract/optimizer preflight: {run_dir}"
            )
        resume_checkpoint = rebase_checkpoint_callback_paths(
            resume_checkpoint, checkpoints_dir
        )
        print(f"[resume-ok] contract-validated checkpoint: {resume_checkpoint}", flush=True)
    else:
        run_dir.mkdir(parents=True)
        (run_dir / "train").mkdir()
        _manifest.write_text(json.dumps(expected_manifest, indent=2, ensure_ascii=False))
        resume_checkpoint = None

    log = run_dir / "runner.log"

    # 训练
    config_name = protocol_cfg["config_name"]
    train_overrides = [
        f"scene={protocol_cfg.get('scene_prefix', '')}{scene}{protocol_cfg.get('scene_suffix', '')}",
        f"difficulty={protocol_cfg['difficulty']}",
        f"train_difficulties={protocol_cfg.get('train_difficulties', [protocol_cfg['difficulty']])}",
        f"val_difficulties={protocol_cfg.get('val_difficulties', [protocol_cfg['difficulty']])}",
        f"train_sampling_scheme={protocol_cfg.get('train_sampling_scheme', 'natural')}",
        f"train_sampling_seed={args.train_sampling_seed}",
        "zero_missing_only=false",
        f"data_root={args.data_root}",
        f"seed={args.seed}",
        f"batch_size={args.batch_size}",
        f"num_workers={args.num_workers}",
        f"epochs={args.epochs}",
        f"monitor={checkpoint_monitor(args.K)}",
        f"precision={args.precision}",
        f"run_manifest_path={_manifest}",
        f"model.target.model.num_modes={args.K}",
        f"lr={args.lr}",
        f"weight_decay={args.weight_decay}",
        f"clean_suffix={protocol_cfg['suffix']}",
    ]
    train_overrides.append(f"model_version={args.variant}")
    train_overrides.append(f"model.target.model.num_modes={args.K}")
    for switch, value in VARIANTS[args.variant].items():
        train_overrides.append(
            f"model.target.model.{switch}={str(value).lower() if isinstance(value, bool) else value}"
        )
    if args.init_checkpoint is not None:
        train_overrides.append(f"pretrained_weights={args.init_checkpoint}")
        train_overrides.append("checkpoint=null")
    if args.smoke:
        train_overrides += [f"limit_train_batches={args.limit_batches}",
                            f"limit_val_batches={args.limit_batches}"]
    train_cmd = [PY, "-u", "train.py",
                 f"--config-name={config_name}"] + train_overrides + [
        f"hydra.run.dir={run_dir / 'train'}"]

    # 断点续训：Lightning may version last.ckpt as last-vN.ckpt after resume.
    # Re-discover the furthest valid checkpoint after every failed attempt.
    rc = 1
    for attempt in range(1, getattr(args, "max_train_retries", 6) + 1):
        cmd = list(train_cmd)
        resume_checkpoint = latest_valid_resume_checkpoint(
            checkpoints_dir, expected_manifest, optimizer_signature
        )
        if attempt > 1 and resume_checkpoint is None:
            print("[resume-stop] no contract-valid checkpoint after failed attempt", flush=True)
            break
        if resume_checkpoint is not None:
            resume_checkpoint = rebase_checkpoint_callback_paths(
                resume_checkpoint, checkpoints_dir
            )
            cmd.append(f"checkpoint={resume_checkpoint}")
            print(f"[resume] attempt={attempt} from {resume_checkpoint}", flush=True)
        rc = sh(cmd, log, env=gpu_env)
        if rc == 0:
            break
        print(f"[train-failed] attempt={attempt} rc={rc}", flush=True)
        if latest_valid_resume_checkpoint(
                checkpoints_dir, expected_manifest, optimizer_signature) is None:
            break  # 无断点可续，放弃
    if rc != 0:
        return {"scene": scene, "status": "train_failed", "dir": str(run_dir), "rc": rc}

    # checkpoint：严格按最终输出头的验证指标选点，不使用最后 epoch。
    try:
        best_epoch, best_val, ckpt = select_best_checkpoint(
            run_dir / "train", checkpoint_monitor(args.K)
        )
    except RuntimeError as error:
        return {
            "scene": scene,
            "status": "checkpoint_selection_failed",
            "dir": str(run_dir),
            "error": str(error),
        }

    # 评估：同一 checkpoint 只评估当前条件的 test split。
    test_difficulties = protocol_cfg.get("test_difficulties", [protocol_cfg["difficulty"]])
    evaluations = []
    for test_difficulty in test_difficulties:
        eval_root = run_dir / "eval" / test_difficulty
        existing = prepare_eval_output(
            eval_root, scene, test_difficulty, args.variant, args.seed
        )
        if existing is not None:
            print(f"[eval-reuse] {scene}/{test_difficulty} 已有有效结果，跳过重跑", flush=True)
            evaluations.append({
                "difficulty": test_difficulty,
                "status": "complete",
                "rc": 0,
                "reused": True,
                "output_root": str(eval_root),
            })
            continue
        eval_cmd = [
            PY, "-u", str(EVAl_SCRIPT),
            "--data-root", args.data_root,
            "--scene", scene,
            "--difficulty", test_difficulty,
            "--condition", protocol_cfg["condition"],
            "--protocol", args.protocol,
            "--split", "test",
            "--variant", args.variant,
            "--K", str(args.K),
            "--seed", str(args.seed),
            "--checkpoint", str(ckpt),
            "--output-root", str(run_dir / "eval" / test_difficulty),
        ]
        if args.smoke:
            eval_cmd += ["--max-batches", str(args.limit_batches)]
        rc_eval = sh(eval_cmd, log, env=gpu_env)
        evaluations.append({
            "difficulty": test_difficulty,
            "status": "complete" if rc_eval == 0 else "eval_failed",
            "rc": rc_eval,
            "output_root": str(run_dir / "eval" / test_difficulty),
        })
    status = "complete" if all(item["status"] == "complete" for item in evaluations) else "eval_failed"
    return {
        "scene": scene,
        "status": status,
        "dir": str(run_dir),
        "ckpt": str(ckpt),
        "best_epoch": best_epoch,
        "best_val": best_val,
        "monitor": checkpoint_monitor(args.K),
        "K": args.K,
        "test_difficulties": test_difficulties,
        "evaluations": evaluations,
        "training_mode": "retrain_missing_data",
    }


def run_one_scene(args, scene, protocol_cfg, manifest, gpu_env):
    """Serialize one scene run under an exclusive output-directory lock."""
    tag = f"{args.variant}_{scene}_{args.protocol}_seed{args.seed}"
    tag += "_uni"
    run_dir = Path(args.output_root) / tag
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    with output_directory_lock(run_dir):
        return _run_one_scene_locked(args, scene, protocol_cfg, manifest, gpu_env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=DEFAULT_PROTOCOL, choices=list(PROTOCOLS))
    ap.add_argument(
        "--variant",
        default=DEFAULT_VARIANT,
        choices=list(VARIANTS) + list(_LEGACY_VARIANT_ALIASES),
    )
    ap.add_argument("--scenes", nargs="+", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    epochs_default = 100
    ap.add_argument("--epochs", type=int, default=epochs_default)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--train-sampling-seed", type=int, default=None,
                    help="sampler seed；默认跟随 --seed")
    ap.add_argument("--K", type=int, default=DIRECT_NUM_MODES, choices=[DIRECT_NUM_MODES])
    ap.add_argument("--output-root", default="outputs/mast_conditions")
    ap.add_argument(
        "--init-checkpoint",
        default=None,
        help="optional compatible MAST checkpoint loaded before training",
    )
    ap.add_argument("--allow-scene-partition", action="store_true",
                    help="allow disjoint subsets of the five scenes for coordinated GPU lanes")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-train-retries", type=int, default=6,
                    help="训练被杀后自动断点续训的最大重试次数")
    ap.add_argument("--screening", action="store_true",
                    help="标记为筛选实验（正式非确认性）")
    ap.add_argument("--limit-batches", type=int, default=2, help="smoke 用")
    args = ap.parse_args()
    args.variant = _LEGACY_VARIANT_ALIASES.get(args.variant, args.variant)
    if args.train_sampling_seed is None:
        args.train_sampling_seed = args.seed

    args.scenes = resolve_scenes(args.scenes)

    if args.K != DIRECT_NUM_MODES:
        raise SystemExit("Clean/Easy/Hard formal conditions require K=20")

    protocol_cfg = PROTOCOLS[args.protocol]
    if args.data_root is None:
        args.data_root = protocol_cfg["data_root"]
    args.data_root = str(Path(args.data_root).expanduser().resolve())
    if args.init_checkpoint is not None:
        args.init_checkpoint = str(Path(args.init_checkpoint).expanduser().resolve())
        if not Path(args.init_checkpoint).is_file():
            raise SystemExit(f"initialization checkpoint not found: {args.init_checkpoint}")
    if getattr(args, "paired_init", None) is not None:
        raise SystemExit("--paired-init was retired; use --init-checkpoint")

    gpu_env = dict(os.environ)
    gpu_env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    gpu_env["PYTHONNOUSERSITE"] = "1"
    gpu_env["PYTHONPATH"] = "."

    manifest = build_manifest(args, protocol_cfg)
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    results = []
    for scene in args.scenes:
        try:
            r = run_one_scene(args, scene, protocol_cfg, manifest, gpu_env)
        except Exception:
            err = traceback.format_exc()
            print(err, file=sys.stderr)
            r = {"scene": scene, "status": "exception", "traceback": err}
        results.append(r)
        print(f"[{scene}] {r['status']}", flush=True)

    with open(Path(args.output_root) / f"runs_{args.variant}_{args.protocol}_seed{args.seed}.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
