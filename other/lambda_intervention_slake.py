
#!/usr/bin/env python3
"""SLAKE A3: paired lambda intervention, no retraining or LLM calls."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from config.slake.stage2_eval_config_slake import Stage2EvalConfig
from evaling import stage2_validate_checkpoints_slake as validation
from utils.training.stage1_checkpoint_utils import get_visual_adapter


TARGET_LAMBDA = 0.4
SIGNATURE_PREFIX = "f49f3ea5"


def arguments():
    parser = argparse.ArgumentParser(
        description="A3 lambda intervention on SLAKE Validation"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stage1_seed", type=int, default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_tag", default="main")
    parser.add_argument("--stage1_run_tag", default="main")
    parser.add_argument(
        "--repeat_control",
        action="store_true",
        help="Repeat original inference to check numerical variation",
    )
    parser.add_argument(
        "--output_root", type=Path, default=None
    )
    return parser.parse_args()


def reset_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def compare_records(a, b, output_csv):
    if len(a) != len(b):
        raise RuntimeError(
            f"Different sample counts: {len(a)} vs {len(b)}"
        )

    changed = []
    raw_changed = 0
    normalized_changed = 0
    correctness_changed = 0

    for idx, (x, y) in enumerate(zip(a, b)):

        # Verify the same Validation examples in the same order
        for key in (
            "index",
            "image_path",
            "question",
            "gt_raw",
            "question_category",
        ):
            if x[key] != y[key]:
                raise RuntimeError(
                    f"Data mismatch at row {idx}: {key}"
                )

        raw_diff = x["pred_raw"] != y["pred_raw"]
        norm_diff = x["pred_norm"] != y["pred_norm"]
        correct_diff = (
            bool(x["final_correct"])
            != bool(y["final_correct"])
        )

        raw_changed += int(raw_diff)
        normalized_changed += int(norm_diff)
        correctness_changed += int(correct_diff)

        if raw_diff or norm_diff or correct_diff:
            changed.append({
                "index": x["index"],
                "question": x["question"],
                "ground_truth": x["gt_raw"],
                "original_prediction": x["pred_raw"],
                "forced_prediction": y["pred_raw"],
                "original_norm": x["pred_norm"],
                "forced_norm": y["pred_norm"],
                "original_correct": x["final_correct"],
                "forced_correct": y["final_correct"],
            })

    fields = [
        "index",
        "question",
        "ground_truth",
        "original_prediction",
        "forced_prediction",
        "original_norm",
        "forced_norm",
        "original_correct",
        "forced_correct",
    ]

    with output_csv.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=fields
        )
        writer.writeheader()
        writer.writerows(changed)

    return {
        "sample_count": len(a),
        "raw_changed": raw_changed,
        "normalized_changed": normalized_changed,
        "correctness_changed": correctness_changed,
    }


def main():
    args = arguments()

    if not re.fullmatch(
        r"(?:checkpoint-\d+|final_weights)",
        args.checkpoint,
    ):
        raise ValueError(
            "Use checkpoint-N or final_weights"
        )

    stage1_seed = (
        args.seed
        if args.stage1_seed is None
        else args.stage1_seed
    )

    cfg = Stage2EvalConfig(
        ablation_id="A3",
        seed=args.seed,
        stage1_seed=stage1_seed,
        run_tag=args.run_tag,
        stage1_run_tag=args.stage1_run_tag,
        strict_only=True,
    )

    # Protect against wrong architecture or LR experiment
    if not cfg.architecture_fingerprint.startswith(
        SIGNATURE_PREFIX
    ):
        raise RuntimeError(
            "A3 architecture fingerprint mismatch"
        )

    if "LambdaLR5em5" not in cfg.lr_tag:
        raise RuntimeError(
            f"Unexpected LR configuration: {cfg.lr_tag}"
        )

    if cfg.do_sample:
        raise RuntimeError(
            "Paired intervention requires do_sample=False"
        )

    checkpoint = (
        Path(cfg.stage2_run_dir) / args.checkpoint
    )

    # Validate manifest, architecture and saved weights
    validation.validate_stage2_checkpoint(
        checkpoint, cfg
    )

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_root = (
        args.output_root
        if args.output_root is not None
        else (
            Path(cfg.eval_run_dir)
            / "lambda_intervention"
            / args.checkpoint
            / stamp
        )
    ).resolve()

    # Never overwrite an existing experiment
    output_root.mkdir(
        parents=True, exist_ok=False
    )

    print("=" * 65)
    print("A3 Lambda Intervention")
    print("=" * 65)
    print("Seed:", args.seed)
    print("Checkpoint:", checkpoint)
    print("Output:", output_root)
    print("Protocol: strict_only")
    print("No DeepSeek requests will be made.")

    adapter_file = (
        checkpoint / "visual_adapter.pt"
    )
    adapter_hash = sha256(adapter_file)

    original_builder = (
        validation.build_model_for_checkpoint
    )
    original_output = cfg.validation_output_dir

    results = {}

    modes = ["learned", "forced_0p4"]

    if args.repeat_control:
        modes.append("learned_repeat")

    for mode in modes:

        # Same random seed before every inference
        reset_seed(args.seed)

        def build_with_intervention(
            config,
            loaded_checkpoint,
            _mode=mode,
        ):
            # Official loader: Qwen + LoRA + Visual Adapter
            loaded = original_builder(
                config, loaded_checkpoint
            )
            model = loaded[0]

            adapter = get_visual_adapter(model)

            if adapter is None:
                raise RuntimeError(
                    "Visual Adapter was not loaded"
                )

            if getattr(adapter, "lambda_a", None) is None:
                raise RuntimeError(
                    "Missing learnable lambda_a"
                )

            before = torch.sigmoid(
                adapter.lambda_a.detach().float()
            ).item()

            # Only one parameter is changed, in memory
            if _mode == "forced_0p4":
                target_logit = math.log(
                    TARGET_LAMBDA
                    / (1.0 - TARGET_LAMBDA)
                )

                with torch.no_grad():
                    adapter.lambda_a.fill_(
                        target_logit
                    )

            after = torch.sigmoid(
                adapter.lambda_a.detach().float()
            ).item()

            if _mode == "forced_0p4":
                if abs(after - TARGET_LAMBDA) > 1e-6:
                    raise RuntimeError(
                        "Lambda intervention failed"
                    )

            results[_mode] = {
                "original_lambda": before,
                "actual_lambda": after,
            }

            print(
                f"[{_mode}] "
                f"Lambda: {before:.9f} -> {after:.9f}"
            )

            return loaded

        # Temporarily patch the official loader
        try:
            validation.build_model_for_checkpoint = (
                build_with_intervention
            )

            # Separate directory, never the official Validation
            cfg.validation_output_dir = str(
                output_root / mode
            )

            metrics = validation.evaluate_checkpoint(
                checkpoint,
                cfg,
                split="validation",
                llm_client=None,
                llm_cfg=None,
            )

            results[mode]["strict_accuracy"] = (
                metrics["overall_strict_acc"]
            )

            results[mode]["routing"] = (
                metrics.get("routing", {})
            )

        finally:
            validation.build_model_for_checkpoint = (
                original_builder
            )
            cfg.validation_output_dir = (
                original_output
            )

    # Read both sets of per-sample predictions
    original_records = read_jsonl(
        output_root
        / "learned"
        / checkpoint.name
        / "samples.jsonl"
    )

    forced_records = read_jsonl(
        output_root
        / "forced_0p4"
        / checkpoint.name
        / "samples.jsonl"
    )

    comparison = compare_records(
        original_records,
        forced_records,
        output_root / "changed_predictions.csv",
    )

    control_comparison = None

    if args.repeat_control:
        repeated_records = read_jsonl(
            output_root
            / "learned_repeat"
            / checkpoint.name
            / "samples.jsonl"
        )

        control_comparison = compare_records(
            original_records,
            repeated_records,
            output_root / "control_repeat_changes.csv",
        )

    # Save experiment provenance and comparison
    summary = {
        "dataset": "SLAKE",
        "split": "validation",
        "ablation_id": "A3",
        "seed": args.seed,
        "stage1_seed": stage1_seed,
        "checkpoint": str(checkpoint.resolve()),
        "visual_adapter_sha256": adapter_hash,
        "protocol": "strict_only",
        "do_sample": cfg.do_sample,
        "max_new_tokens": cfg.max_new_tokens,
        "results": results,
        "comparison": comparison,
        "control_repeat_comparison": control_comparison,
    }

    summary_file = (
        output_root / "intervention_summary.json"
    )

    summary_file.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("INTERVENTION RESULTS")
    print("=" * 65)

    print(
        "Learned vs Forced:",
        json.dumps(comparison, ensure_ascii=False),
    )

    if control_comparison is not None:
        print(
            "Learned vs Repeat:",
            json.dumps(
                control_comparison,
                ensure_ascii=False,
            ),
        )

    print("\nSaved:", summary_file)
    print(
        "Saved:",
        output_root / "changed_predictions.csv"
    )


if __name__ == "__main__":
    main()