"""CM-DA-SSM Stage 2 · VQA-Med 2021 Task 1 Validation（支持多参考答案）。"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config.vqa_med_2021.stage2_eval_config_vqa_med_2021 import Stage2EvalConfig
from datas.vqa_med_2021_datasets import VQAMED2021Dataset
from evaling.stage2_validate_checkpoints_slake import (
    DIAGNOSTIC_DIRECTIONS,
    _diagnostic_field_names,
    _enable_adapter_diagnostics,
    _file_sha256,
    _install_generation_forward,
    _stats_for_image,
    get_llm_judge,
)
from training.stage2_trainer_vqa_med_2021 import (
    DATASET_LABEL,
    STAGE2_FORMAT_VERSION,
    _load_lora_strict,
)
from utils.data_tools.collator.vqa_med_2021.vqa_med_2021_eval_collator import (
    VQAMED2021EvalCollator,
)
from utils.data_tools.prompt_cleaning.vqa_med_2021_answer_cleaning import (
    vqa_med_2021_answer_eval_cleaning,
    vqa_med_2021_references_eval_cleaning,
)
from utils.training.stage1_checkpoint_utils import (
    get_visual_adapter,
    restore_visual_adapter_strict,
)


def read_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--check_config_only", action="store_true")
    parser.add_argument("--strict_only", action="store_true")
    options, _ = parser.parse_known_args()
    return options


def validate_stage2_checkpoint(path: str | Path, cfg: Stage2EvalConfig) -> dict:
    p = Path(path).resolve()
    root = Path(cfg.stage2_run_dir).resolve()
    if p.parent != root or not (
        p.name == "final_weights" or re.fullmatch(r"checkpoint-\d+", p.name)
    ):
        raise RuntimeError(f"权重目录不属于当前 {DATASET_LABEL} Stage 2 运行：{p}")

    manifest_path = p / "stage2_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"缺少 CM-DA-SSM Stage 2 manifest：{manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "format_version": STAGE2_FORMAT_VERSION,
        "dataset": DATASET_LABEL,
        "ablation_id": cfg.ablation_id,
        "architecture_fingerprint": cfg.architecture_fingerprint,
        "stage1_weights_dir": cfg.stage1_weights_dir,
        "seed": cfg.seed,
        "stage1_seed": cfg.stage1_seed,
        "run_tag": cfg.run_tag,
        "stage1_run_tag": cfg.stage1_run_tag,
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise RuntimeError(
                f"Stage 2 checkpoint 字段 {key} 不匹配："
                f"expected={value!r} actual={manifest.get(key)!r}"
            )
    if manifest.get("architecture_parameters") != cfg.architecture_parameters():
        raise RuntimeError("Stage 2 checkpoint 完整架构配置不匹配。")

    if not (p / "adapter_config.json").is_file():
        raise FileNotFoundError(f"缺少 LoRA adapter_config.json：{p}")
    lora_files = [
        file for name in ("adapter_model.safetensors", "adapter_model.bin")
        if (file := p / name).is_file()
    ]
    if len(lora_files) != 1:
        raise RuntimeError(f"需要唯一的 Stage 2 LoRA 权重：{p}")

    visual_path = p / "visual_adapter.pt"
    if cfg.enable_visual_adapter:
        if not visual_path.is_file():
            raise FileNotFoundError(f"缺少 Stage 2 Visual Adapter：{visual_path}")
        if manifest.get("visual_adapter_sha256") != _file_sha256(visual_path):
            raise RuntimeError(f"Stage 2 Visual Adapter SHA256 不匹配：{p}")
    elif visual_path.exists():
        raise RuntimeError("A0 checkpoint 不应包含 Visual Adapter。")
    return manifest


def discover_checkpoints(cfg: Stage2EvalConfig) -> list[Path]:
    root = Path(cfg.stage2_run_dir)
    if cfg.eval_final_weights_only:
        names = [root / "final_weights"]
    else:
        names = sorted(
            (
                item for item in root.glob("checkpoint-*")
                if item.is_dir() and re.fullmatch(r"checkpoint-\d+", item.name)
            ),
            key=lambda p: int(p.name.split("-")[-1]),
        )
        final_path = root / "final_weights"
        if final_path.is_dir():
            names.append(final_path)
    if not names:
        raise FileNotFoundError(f"没有发现 {DATASET_LABEL} Stage 2 checkpoint：{root}")
    for name in names:
        validate_stage2_checkpoint(name, cfg)
    return names


def build_model_for_checkpoint(cfg: Stage2EvalConfig, checkpoint: Path):
    from utils.qwen3vl.qwen3_vl_8B_cm_da_ssm_lora_wrapper import (
        Qwen3VLLoraAndCMDASSMWrapper,
    )
    from utils.qwen3vl.qwen3_vl_8B_quant_loader import Qwen3VLQuantizedLoader

    validate_stage2_checkpoint(checkpoint, cfg)

    loader = Qwen3VLQuantizedLoader(
        model_path=cfg.model_name_or_path,
        processor_path=cfg.model_name_or_path,
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=cfg.bnb_4bit_compute_dtype,
        torch_dtype=cfg.torch_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map="auto",
    )
    base_model, processor = loader.load()
    processor.tokenizer.padding_side = "left"

    biomed_extractor = biomed_transform = biomed_tokenizer = None
    if cfg.requires_biomedclip:
        from utils.biomedclip.biomed_clip_loader import load_biomedclip
        biomed_extractor, biomed_transform, biomed_tokenizer = load_biomedclip(
            biomedclip_path=cfg.biomedclip_path,
            print_rank=cfg.print_rank,
        )

    kwargs = cfg.wrapper_kwargs(biomed_extractor=biomed_extractor)
    kwargs["gradient_checkpointing"] = False
    model = Qwen3VLLoraAndCMDASSMWrapper(**kwargs).wrap(base_model)

    _load_lora_strict(model, checkpoint)
    restore_visual_adapter_strict(model, cfg=cfg, directory=checkpoint)
    model.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    if cfg.requires_biomedclip:
        _install_generation_forward(model)

    return model, processor, biomed_transform, biomed_tokenizer


def _create_loader(cfg: Stage2EvalConfig, processor, transform, tokenizer, split: str):
    if split == "validation":
        jsonl_path = cfg.vqa_med_2021_validation_jsonl_path
        expected_count = cfg.vqa_med_2021_validation_expected_count
        max_samples = cfg.max_vqa_med_2021_val_samples
    else:
        jsonl_path = cfg.vqa_med_2021_test_jsonl_path
        expected_count = cfg.vqa_med_2021_test_expected_count
        max_samples = cfg.max_vqa_med_2021_test_samples

    dataset: Any = VQAMED2021Dataset(
        jsonl_path=jsonl_path,
        expected_split=split,
        expected_count=expected_count,
        verify_images=cfg.vqa_med_2021_verify_images,
        strict=cfg.vqa_med_2021_dataset_strict,
    )
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_vqa_med_2021_*_samples 必须为正整数。")
        dataset = Subset(dataset, range(min(max_samples, len(dataset))))
    if len(dataset) == 0:
        raise RuntimeError(f"{DATASET_LABEL} {split} 数据集为空。")

    collator = VQAMED2021EvalCollator(
        processor=processor,
        cfg=cfg,
        biomed_transform=transform,
        biomed_tokenizer=tokenizer,
    )
    return DataLoader(
        dataset,
        batch_size=cfg.per_device_eval_batch_size,
        collate_fn=collator,
        num_workers=cfg.dataloader_num_workers,
        shuffle=False,
    )


def _build_multi_ref_judge_prompt(
    question: str,
    references_raw: list[str],
    references_norm: list[str],
    pred_raw: str,
    pred_norm: str,
) -> str:
    return (
        f"Question: {str(question).strip()}\n"
        "Raw Acceptable Ground Truth Answers: "
        f"{json.dumps(list(references_raw), ensure_ascii=False)}\n"
        "Normalized Acceptable Ground Truth Answers: "
        f"{json.dumps(list(references_norm), ensure_ascii=False)}\n"
        f"Raw Prediction: {str(pred_raw).strip()}\n"
        f"Normalized Prediction: {str(pred_norm).strip()}\n\n"
        "Each ground-truth item is an alternative acceptable answer. "
        "Judge the prediction as correct when it is clinically equivalent "
        "to any one acceptable answer. Return the raw JSON object directly."
    )


def _parse_judge_response(response_text: str) -> dict:
    if response_text == "ERROR":
        return {"score": "incorrect", "reasoning": "API Request Failed."}

    text = response_text.strip()
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return {"score": "incorrect", "reasoning": f"JSON Decode Error. Raw Output: {text}"}

    if result.get("score") not in {"correct", "partially_correct", "incorrect"}:
        return {"score": "incorrect", "reasoning": f"Invalid Score generated. Raw Output: {text}"}

    result["reasoning"] = (
        result.get("reasoning")
        or result.get("reason")
        or result.get("explanation")
        or "No reasoning provided by model."
    )
    return result


def judge_records(records: list[dict], llm_client, llm_config) -> None:
    if llm_client is None:
        return
    system_prompt = (
        llm_config.medical_vqa_llm_judge_system_prompt
        + "\nFor VQA-Med 2021, multiple ground truths are "
        "alternative acceptable answers. A prediction is correct "
        "if it is clinically equivalent to any one of them."
    )

    for row in tqdm(records, desc="VQA-Med 2021 LLM Judge"):
        if row["question_category"] != "open" or row["is_norm_match"]:
            continue
        prompt = _build_multi_ref_judge_prompt(
            question=row["question"],
            references_raw=row["references_raw"],
            references_norm=row["references_norm"],
            pred_raw=row["pred_raw"],
            pred_norm=row["pred_norm"],
        )
        response = llm_client.ask(system_prompt, prompt)
        parsed = _parse_judge_response(response)
        row["llm_judge_raw_response"] = response
        row["llm_judge_score"] = parsed["score"]
        row["llm_judge_reason"] = parsed["reasoning"]
        row["final_correct"] = parsed["score"] == "correct"


def calculate_metrics(records: list[dict], cfg: Stage2EvalConfig) -> dict:
    if not records:
        raise RuntimeError(f"没有可评估的 {DATASET_LABEL} 样本。")
    closed = [row for row in records if row["question_category"] == "closed"]
    opened = [row for row in records if row["question_category"] == "open"]
    correct = lambda rows: sum(bool(row["final_correct"]) for row in rows)
    exact_correct = sum(bool(row["is_norm_match"]) for row in records)

    metrics: dict[str, Any] = {
        "metric_protocol": (
            "strict_only" if cfg.strict_only else "strict_plus_deepseek_judge"
        ),
        "closed_count": len(closed),
        "open_count": len(opened),
        "closed_acc": correct(closed) / len(closed) if closed else None,
        "open_strict_acc": correct(opened) / len(opened) if opened else None,
        "overall_strict_acc": correct(records) / len(records),
        "normalized_exact_any_reference": exact_correct / len(records),
    }

    diagnostics = [row for row in records if row.get("lambda_value") is not None]
    if diagnostics:
        metrics["routing"] = {
            f"mean_{name.lower()}": sum(
                float(row[f"direction_{name.lower()}"]) for row in diagnostics
            ) / len(diagnostics)
            for name in DIAGNOSTIC_DIRECTIONS
        }
        for metric in (
            "lambda_value", "rho", "lambda_times_rho",
            "injected_residual_rms", "routing_entropy_normalized",
        ):
            metrics["routing"][f"mean_{metric}"] = sum(
                float(row[metric]) for row in diagnostics
            ) / len(diagnostics)

    by_stream = {}
    for stream_index in range(3):
        prefix = f"deepstack_{stream_index}"
        selected = [
            row for row in records if row.get(f"{prefix}_lambda_value") is not None
        ]
        if selected:
            by_stream[prefix] = {
                f"mean_{name}": sum(float(row[f"{prefix}_{name}"]) for row in selected)
                / len(selected)
                for name in _diagnostic_field_names()
            }
    if by_stream:
        metrics["routing_by_stream"] = by_stream
    return metrics


def write_results(folder: Path, records: list[dict], summary: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "samples.jsonl").open("w", encoding="utf-8") as file:
        for row in records:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (folder / "samples.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            csv_row = {
                k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
                for k, v in row.items()
            }
            writer.writerow(csv_row)
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def evaluate_checkpoint(
    checkpoint: Path,
    cfg: Stage2EvalConfig,
    *,
    split: str,
    llm_client,
    llm_cfg,
) -> dict:
    if split not in {"validation", "test"}:
        raise ValueError(f"未知评测 split：{split}")
    validate_stage2_checkpoint(checkpoint, cfg)
    output_root = Path(
        cfg.validation_output_dir if split == "validation" else cfg.test_output_dir
    )
    output = output_root / checkpoint.name
    print(f"\n🔎 {DATASET_LABEL} {split} · {checkpoint.name}")
    model, processor, transform, tokenizer = build_model_for_checkpoint(cfg, checkpoint)
    loader = _create_loader(cfg, processor, transform, tokenizer, split)
    adapter = get_visual_adapter(model)
    vision = model.base_model.model.model.visual
    device = next(vision.parameters()).device

    holder = None
    original_adapter_forward = None
    if adapter is not None:
        holder, original_adapter_forward = _enable_adapter_diagnostics(adapter)

    records: list[dict] = []
    try:
        with torch.inference_mode():
            for inputs, metadata in tqdm(loader, desc=f"{DATASET_LABEL} {split}"):
                inputs = {
                    key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in inputs.items()
                }
                if holder is not None:
                    holder["streams"] = []
                vision.current_biomed_img_feat = None
                vision.current_biomed_txt_feat = None

                try:
                    if cfg.requires_biomedclip:
                        image = inputs.pop("biomed_image_tensors")
                        text = inputs.pop("biomed_text_tokens")
                        biomed_model = model.biomed_extractor
                        reference = next(biomed_model.parameters())
                        image = image.to(reference.device, dtype=reference.dtype)
                        text = text.to(reference.device)
                        image_feat, text_feat = biomed_model(image, text)
                        vision.current_biomed_img_feat = image_feat.detach()
                        vision.current_biomed_txt_feat = text_feat.detach()

                    generate_kwargs: dict[str, Any] = {
                        "max_new_tokens": cfg.max_new_tokens,
                        "do_sample": cfg.do_sample,
                    }
                    if cfg.do_sample:
                        generate_kwargs["temperature"] = cfg.temperature

                    generated = model.generate(**inputs, **generate_kwargs)
                    new_tokens = [
                        output_ids[len(input_ids):]
                        for input_ids, output_ids in zip(inputs["input_ids"], generated)
                    ]
                    predictions = processor.batch_decode(
                        new_tokens,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    if len(predictions) != len(metadata):
                        raise RuntimeError(f"{DATASET_LABEL} 解码数量与样本数量不一致。")

                    streams = holder["streams"] if holder is not None else []
                    count = len(getattr(vision, "deepstack_visual_indexes", (0, 1, 2)))
                    stream_names = ("pooled",) + tuple(f"deepstack_{i}" for i in range(count))
                    if adapter is not None:
                        if len(streams) != len(stream_names):
                            raise RuntimeError(
                                f"共享 Adapter 诊断流数量不匹配：actual={len(streams)}, "
                                f"expected={len(stream_names)}"
                            )
                        if any(len(details) != len(metadata) for details in streams):
                            raise RuntimeError("多流四方向诊断与样本数不一致。")

                    for index, (prediction, meta) in enumerate(zip(predictions, metadata)):
                        references_raw = [
                            str(ref).strip()
                            for ref in meta.get("references", [])
                            if str(ref).strip()
                        ]
                        if not references_raw:
                            gt_ans = str(meta.get("gt_answer", "")).strip()
                            if gt_ans:
                                references_raw = [gt_ans]

                        references_norm = vqa_med_2021_references_eval_cleaning(
                            references_raw
                        )
                        if not references_norm:
                            raise ValueError(f"参考答案清洗后为空：index={meta.get('index')}")

                        pred_raw = prediction.strip()
                        pred_norm = vqa_med_2021_answer_eval_cleaning(pred_raw)
                        matched = pred_norm in references_norm
                        category = (
                            "closed"
                            if str(meta.get("answer_type", "")).strip().upper() == "CLOSED"
                            else "open"
                        )
                        row = {
                            "index": meta.get("index"),
                            "split": meta.get("split"),
                            "image_id": meta.get("image_id"),
                            "image_path": meta.get("image_path"),
                            "question": meta["question"],
                            "question_type": meta.get("question_type", "Abnormality"),
                            "question_category": category,
                            "gt_raw": str(meta.get("gt_answer", "")),
                            "references_raw": references_raw,
                            "references_norm": references_norm,
                            "pred_raw": pred_raw,
                            "pred_norm": pred_norm,
                            "is_norm_match": matched,
                            "llm_judge_score": None,
                            "llm_judge_reason": None,
                            "llm_judge_raw_response": None,
                            "final_correct": matched,
                        }
                        diagnostic_keys = _diagnostic_field_names()
                        for name in stream_names[1:]:
                            diagnostic_keys.extend(_diagnostic_field_names(name))
                        row.update({key: None for key in diagnostic_keys})
                        if adapter is not None:
                            row.update(_stats_for_image(streams[0][index]))
                            for stream_index, name in enumerate(stream_names[1:], start=1):
                                for key, val in _stats_for_image(
                                    streams[stream_index][index]
                                ).items():
                                    row[f"{name}_{key}"] = val
                        records.append(row)
                finally:
                    vision.current_biomed_img_feat = None
                    vision.current_biomed_txt_feat = None
    finally:
        if adapter is not None:
            adapter.forward = original_adapter_forward
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    judge_records(records, llm_client=llm_client, llm_config=llm_cfg)
    result = {
        "checkpoint": checkpoint.name,
        "checkpoint_path": str(checkpoint.resolve()),
        "split": split,
        "ablation_id": cfg.ablation_id,
        "seed": cfg.seed,
        "stage1_seed": cfg.stage1_seed,
        **calculate_metrics(records, cfg),
    }
    write_results(output, records, result)
    print(
        f"✅ {checkpoint.name} · Overall: {result['overall_strict_acc']:.4%} "
        f"· Exact-Any-Ref: {result['normalized_exact_any_reference']:.4%} "
        f"· Protocol: {result['metric_protocol']}"
    )
    return result


def main():
    options = read_options()
    cfg = Stage2EvalConfig(strict_only=options.strict_only)
    checkpoints = discover_checkpoints(cfg)
    print("Validation 候选 checkpoint：", [item.name for item in checkpoints])
    if options.check_config_only:
        print("✅ Validation 配置与所有 checkpoint manifest 通过预检")
        return

    llm_client, llm_cfg = get_llm_judge(cfg.strict_only)
    results = [
        evaluate_checkpoint(
            item, cfg, split="validation",
            llm_client=llm_client, llm_cfg=llm_cfg,
        )
        for item in checkpoints
    ]
    root = Path(cfg.validation_output_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "leaderboard.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    best = max(results, key=lambda x: x["overall_strict_acc"])
    selected = {
        "dataset": DATASET_LABEL,
        "selection_split": "validation",
        "selection_metric": "overall_strict_acc",
        "metric_protocol": best["metric_protocol"],
        "selected_checkpoint": best["checkpoint"],
        "selected_checkpoint_path": best["checkpoint_path"],
        "validation_score": best["overall_strict_acc"],
        "ablation_id": cfg.ablation_id,
        "architecture_fingerprint": cfg.architecture_fingerprint,
        "seed": cfg.seed,
        "stage1_seed": cfg.stage1_seed,
        "run_tag": cfg.run_tag,
    }
    Path(cfg.best_checkpoint_path).write_text(
        json.dumps(selected, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("🎉 Validation 选出的最佳 checkpoint：", best["checkpoint"])
    print("最佳节点记录：", cfg.best_checkpoint_path)


if __name__ == "__main__":
    main()