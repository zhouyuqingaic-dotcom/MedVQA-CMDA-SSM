"""CM-DA-SSM Stage 2 · VQA-Med 2021 Task 1 训练入口（五组消融统一）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Subset

from config.stage1_train_config_mimic_cxr import TrainConfig as Stage1TrainConfig
from config.vqa_med_2021.stage2_train_config_vqa_med_2021 import Stage2TrainConfig
from datas.vqa_med_2021_datasets import VQAMED2021Dataset
from utils.data_tools.prompt_cleaning.vqa_med_2021_answer_cleaning import (
    vqa_med_2021_answer_train_cleaning,
)
from utils.ddp.ddp_utils import ddp_print
from utils.training.discriminative_optimizer import (
    build_discriminative_adamw,
    format_optimizer_groups,
)
from utils.training.stage1_checkpoint_utils import (
    get_visual_adapter,
    restore_visual_adapter_strict,
    validate_stage1_artifacts,
)

STAGE2_FORMAT_VERSION = "CM-DA-SSM-STAGE2-VQA-MED-2021-V1"
DATASET_LABEL = "VQA-Med 2021"


def parse_options() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CM-DA-SSM Stage 2 VQA-Med 2021 Trainer"
    )
    parser.add_argument("--check_config_only", action="store_true")
    parser.add_argument("--check_data_only", action="store_true")
    parser.add_argument("--smoke_steps", type=int, default=0)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    options, _ = parser.parse_known_args()
    if options.smoke_steps < 0:
        raise ValueError("--smoke_steps 不能为负数。")
    if options.smoke_steps and options.resume_from_checkpoint:
        raise ValueError("smoke_steps 不允许同时使用 Stage 2 断点恢复。")
    return options


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stage1_cfg_for(cfg: Stage2TrainConfig) -> Stage1TrainConfig:
    return Stage1TrainConfig(
        ablation_id=cfg.ablation_id,
        seed=cfg.stage1_seed,
        run_tag=cfg.stage1_run_tag,
        lr_recipe_name=cfg.stage1_lr_recipe_name,
        output_root=cfg.output_root,
        mimic_cxr_cache_prefix=cfg.stage1_mimic_cxr_cache_prefix,
    )


def validate_stage1_for_stage2(cfg: Stage2TrainConfig) -> dict:
    source_cfg = stage1_cfg_for(cfg)
    if Path(source_cfg.final_weights_dir).resolve() != Path(
        cfg.stage1_weights_dir
    ).resolve():
        raise RuntimeError("Stage 2 推导的权重目录与 Stage 1 实际目录不一致。")

    manifest = validate_stage1_artifacts(
        cfg=source_cfg,
        directory=cfg.stage1_weights_dir,
        require_optimizer_state=False,
    )
    cfg.assert_compatible_stage1_manifest(manifest)

    if manifest.get("is_final") is not True:
        raise RuntimeError("Stage 2 必须从已完成的 Stage 1 final_weights 继承。")
    if manifest.get("train_sample_count") != 160000:
        raise RuntimeError(
            "当前 Stage 2 正式实验要求使用 160000 样本的 Stage 1；"
            f"实际为 {manifest.get('train_sample_count')}。"
        )
    if manifest.get("global_step") != 5000:
        raise RuntimeError(
            "当前 Stage 2 正式实验要求 Stage 1 训练 5000 updates；"
            f"实际为 {manifest.get('global_step')}。"
        )
    return manifest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temp.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_train_data(cfg: Stage2TrainConfig):
    """仅读取官方 train.jsonl；validation.jsonl 与 test.jsonl 不参与训练。"""
    raw = VQAMED2021Dataset(
        jsonl_path=cfg.vqa_med_2021_train_jsonl_path,
        expected_split="train",
        expected_count=cfg.vqa_med_2021_train_expected_count,
        verify_images=cfg.vqa_med_2021_verify_images,
        strict=cfg.vqa_med_2021_dataset_strict,
    )

    valid_indices: list[int] = []
    for index in range(len(raw)):
        sample = raw[index]
        question = str(sample.get("question", "")).strip()
        answer = vqa_med_2021_answer_train_cleaning(
            str(sample.get("answer", "")).strip()
        )
        image_path = str(sample.get("image_path", "")).strip()
        if question and answer and image_path and os.path.isfile(image_path):
            valid_indices.append(index)

    if cfg.max_vqa_med_2021_train_samples is not None:
        if cfg.max_vqa_med_2021_train_samples <= 0:
            raise ValueError("max_vqa_med_2021_train_samples 必须为正整数。")
        valid_indices = valid_indices[:cfg.max_vqa_med_2021_train_samples]

    if not valid_indices:
        raise RuntimeError("VQA-Med 2021 train 数据集无有效的问答监督样本。")

    ddp_print(
        f"✅ VQA-Med 2021 Train：原始 {len(raw)} 条，"
        f"有效 {len(valid_indices)} 条，过滤 {len(raw) - len(valid_indices)} 条。",
        print_rank=cfg.print_rank,
    )
    ddp_print(
        "    本次训练仅使用 train.jsonl；validation.jsonl 和 test.jsonl 不参与训练。",
        print_rank=cfg.print_rank,
    )
    return Subset(raw, valid_indices)


def _load_lora_strict(peft_model, weights_dir: Path) -> None:
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    path_safe = weights_dir / "adapter_model.safetensors"
    path_bin = weights_dir / "adapter_model.bin"
    if path_safe.is_file():
        from safetensors.torch import load_file
        incoming = load_file(str(path_safe), device="cpu")
    elif path_bin.is_file():
        incoming = torch.load(path_bin, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"未找到 LoRA 权重文件：{weights_dir}")

    if not isinstance(incoming, dict) or not incoming:
        raise RuntimeError("LoRA state_dict 为空或格式错误。")

    set_peft_model_state_dict(peft_model, incoming)
    restored = get_peft_model_state_dict(peft_model)

    if set(incoming) != set(restored):
        missing = sorted(set(incoming) - set(restored))
        unexpected = sorted(set(restored) - set(incoming))
        raise RuntimeError(
            f"LoRA 键不一致：缺少={missing[:5]}, 多余={unexpected[:5]}"
        )

    for key, expected in incoming.items():
        actual = restored[key].detach().cpu()
        expected_in_model_dtype = expected.to(dtype=actual.dtype)
        if actual.shape != expected.shape or not torch.equal(
            actual, expected_in_model_dtype
        ):
            raise RuntimeError(f"LoRA 权重恢复后数值不一致：{key}")


def build_training_args(cfg, output_dir: str, smoke_steps: int = 0):
    from transformers import TrainingArguments

    return TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        max_steps=smoke_steps if smoke_steps > 0 else cfg.max_steps,
        learning_rate=cfg.lora_learning_rate,
        optim="adamw_torch",
        weight_decay=cfg.weight_decay,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_steps=cfg.warmup_steps,
        max_grad_norm=cfg.max_grad_norm,
        logging_steps=1 if smoke_steps else cfg.logging_steps,
        save_strategy="no" if smoke_steps else "steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        save_only_model=False,
        bf16=cfg.torch_dtype in ("bfloat16", torch.bfloat16),
        fp16=cfg.torch_dtype in ("float16", torch.float16),
        dataloader_num_workers=cfg.dataloader_num_workers,
        gradient_checkpointing=False,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
    )


def _stage2_manifest(cfg, stage1_manifest: dict, global_step: int, train_count: int):
    return {
        "format_version": STAGE2_FORMAT_VERSION,
        "dataset": DATASET_LABEL,
        "stage": "Stage2",
        "ablation_id": cfg.ablation_id,
        "architecture_fingerprint": cfg.architecture_fingerprint,
        "architecture_parameters": cfg.architecture_parameters(),
        "stage1_weights_dir": cfg.stage1_weights_dir,
        "stage1_global_step": stage1_manifest.get("global_step"),
        "stage1_architecture_fingerprint": stage1_manifest.get(
            "architecture_fingerprint"
        ),
        "seed": cfg.seed,
        "stage1_seed": cfg.stage1_seed,
        "run_tag": cfg.run_tag,
        "stage1_run_tag": cfg.stage1_run_tag,
        "global_step": int(global_step),
        "train_sample_count": int(train_count),
        "training_settings": {
            "per_device_train_batch_size": cfg.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "num_train_epochs": cfg.num_train_epochs,
            "lora_learning_rate": cfg.lora_learning_rate,
            "ssm_learning_rate": cfg.ssm_learning_rate,
            "visual_projection_learning_rate": cfg.visual_projection_learning_rate,
            "cm_radf_learning_rate": cfg.cm_radf_learning_rate,
            "lambda_learning_rate": cfg.lambda_learning_rate,
            "visual_norm_learning_rate": cfg.visual_norm_learning_rate,
            "warmup_steps": cfg.warmup_steps,
        },
    }


def save_stage2_sidecars(
    *,
    model,
    directory: str | Path,
    cfg,
    stage1_manifest: dict,
    global_step: int,
    train_count: int,
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    adapter = get_visual_adapter(model)

    if cfg.enable_visual_adapter:
        if adapter is None:
            raise RuntimeError("Stage 2 缺少预期的视觉 Adapter。")
        state = {
            name: tensor.detach().cpu().contiguous().clone()
            for name, tensor in adapter.state_dict().items()
        }
        temp = directory / f"visual_adapter.pt.tmp.{os.getpid()}"
        try:
            torch.save(state, temp)
            os.replace(temp, directory / "visual_adapter.pt")
        finally:
            temp.unlink(missing_ok=True)
    elif adapter is not None:
        raise RuntimeError("A0 不应出现视觉 Adapter。")

    metadata = _stage2_manifest(cfg, stage1_manifest, global_step, train_count)
    file_adapter = directory / "visual_adapter.pt"
    metadata["visual_adapter_sha256"] = (
        _sha256(file_adapter) if cfg.enable_visual_adapter else None
    )
    _write_json_atomic(directory / "stage2_manifest.json", metadata)


def create_checkpoint_callback(cfg, stage1_manifest, train_count):
    from transformers import TrainerCallback

    class SaveStage2Callback(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if not state.is_world_process_zero:
                return control
            directory = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            save_stage2_sidecars(
                model=kwargs["model"],
                directory=directory,
                cfg=cfg,
                stage1_manifest=stage1_manifest,
                global_step=state.global_step,
                train_count=train_count,
            )
            return control

    return SaveStage2Callback()


def resolve_resume_checkpoint(cfg, output_dir: str, requested: str | None):
    root = Path(output_dir).resolve()
    checkpoints = sorted(
        (
            p for p in root.glob("checkpoint-*")
            if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)
        ),
        key=lambda p: int(p.name.rsplit("-", 1)[1]),
        reverse=True,
    )

    final_path = root / "final_weights"
    if requested is None:
        if checkpoints or final_path.exists():
            raise RuntimeError(
                f"当前 {DATASET_LABEL} Stage 2 输出目录已有 checkpoint/final_weights。"
                "如需恢复请用 --resume_from_checkpoint auto，"
                "如需重训请更换 --run_tag；不要覆盖原结果。"
            )
        return None

    if requested != "auto":
        candidate = Path(requested).resolve()
        if candidate.parent != root or candidate not in checkpoints:
            raise ValueError("只能恢复当前 Stage 2 输出目录内的 checkpoint-N。")
        checkpoints = [candidate]

    for checkpoint in checkpoints:
        manifest_path = checkpoint / "stage2_manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("format_version") != STAGE2_FORMAT_VERSION
            or manifest.get("architecture_fingerprint") != cfg.architecture_fingerprint
            or manifest.get("ablation_id") != cfg.ablation_id
            or manifest.get("seed") != cfg.seed
            or manifest.get("stage1_weights_dir") != cfg.stage1_weights_dir
        ):
            continue

        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt")
        if any(not (checkpoint / item).is_file() for item in required):
            continue
        if not list(checkpoint.glob("rng_state*.pth")):
            continue
        if cfg.enable_visual_adapter:
            adapter_path = checkpoint / "visual_adapter.pt"
            if not adapter_path.is_file():
                continue
            if manifest.get("visual_adapter_sha256") != _sha256(adapter_path):
                continue
        return str(checkpoint)

    raise RuntimeError(f"找不到当前 {DATASET_LABEL} Stage 2 的完整且匹配的 checkpoint。")


def print_config(cfg, stage1_manifest: dict) -> None:
    ddp_print("\n" + "=" * 72, print_rank=cfg.print_rank)
    ddp_print(f"🚀 CM-DA-SSM Stage 2 · {DATASET_LABEL}", print_rank=cfg.print_rank)
    ddp_print(
        f"    Ablation={cfg.ablation_id}, Seed={cfg.seed}, "
        f"Stage1Seed={cfg.stage1_seed}, Stage1Step={stage1_manifest.get('global_step')}",
        print_rank=cfg.print_rank,
    )
    ddp_print(
        f"    Fusion={cfg.fusion_mode}, Lambda={cfg.lambda_mode}, "
        f"LambdaInit={cfg.lambda_init}, Eta={cfg.eta}, "
        f"RMS={cfg.use_rms_norm}, BioMedCLIP={cfg.requires_biomedclip}",
        print_rank=cfg.print_rank,
    )
    ddp_print(
        f"    Stage1 weights={cfg.stage1_weights_dir}\n"
        f"    Stage2 output={cfg.output_dir}\n"
        f"    Stage2 LR={cfg.lr_tag}",
        print_rank=cfg.print_rank,
    )
    ddp_print("=" * 72, print_rank=cfg.print_rank)


def main():
    options = parse_options()
    cfg = Stage2TrainConfig()
    set_seed(cfg.seed)

    stage1_manifest = validate_stage1_for_stage2(cfg)
    print_config(cfg, stage1_manifest)

    if options.check_config_only:
        ddp_print("✅ Stage 2 配置 / Stage 1 完整性预检通过。")
        return

    train_dataset = load_train_data(cfg)
    if options.check_data_only:
        ddp_print(f"✅ {DATASET_LABEL} 训练集独立预检通过。")
        return

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if local_rank >= 0:
        torch.cuda.set_device(local_rank)

    output_dir = (
        cfg.output_dir + f"_smoke_steps{options.smoke_steps}"
        if options.smoke_steps else cfg.output_dir
    )
    resume_dir = (
        None if options.smoke_steps
        else resolve_resume_checkpoint(
            cfg=cfg, output_dir=output_dir,
            requested=options.resume_from_checkpoint,
        )
    )
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    from transformers import Trainer
    from utils.data_tools.collator.vqa_med_2021.vqa_med_2021_train_collator import (
        VQAMED2021TrainCollator,
    )
    from utils.qwen3vl.qwen3_vl_8B_cm_da_ssm_lora_wrapper import (
        Qwen3VLLoraAndCMDASSMWrapper,
    )
    from utils.qwen3vl.qwen3_vl_8B_quant_loader import Qwen3VLQuantizedLoader

    loader = Qwen3VLQuantizedLoader(
        model_path=cfg.model_name_or_path,
        processor_path=cfg.model_name_or_path,
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=cfg.bnb_4bit_compute_dtype,
        torch_dtype=cfg.torch_dtype,
        attn_implementation=cfg.attn_implementation,
        device_map={"": local_rank} if local_rank >= 0 else "auto",
    )
    base_model, processor = loader.load()
    processor.tokenizer.padding_side = "right"

    biomed_extractor = biomed_transform = biomed_tokenizer = None
    if cfg.requires_biomedclip:
        from utils.biomedclip.biomed_clip_loader import load_biomedclip
        biomed_extractor, biomed_transform, biomed_tokenizer = load_biomedclip(
            biomedclip_path=cfg.biomedclip_path,
            print_rank=cfg.print_rank,
        )

    wrapper = Qwen3VLLoraAndCMDASSMWrapper(
        **cfg.wrapper_kwargs(biomed_extractor=biomed_extractor)
    )
    model = wrapper.wrap(base_model)

    stage1_dir = Path(cfg.stage1_weights_dir)
    _load_lora_strict(model, stage1_dir)
    restore_visual_adapter_strict(model, cfg=cfg, directory=stage1_dir)

    if resume_dir is not None:
        restore_visual_adapter_strict(model, cfg=cfg, directory=resume_dir)

    ddp_print(
        f"✅ 完整继承 Stage 1：LoRA + "
        f"{'Visual Adapter' if cfg.enable_visual_adapter else 'LoRA-only'}",
        print_rank=cfg.print_rank,
    )

    collator = VQAMED2021TrainCollator(
        processor=processor,
        cfg=cfg,
        biomed_transform=biomed_transform,
        biomed_tokenizer=biomed_tokenizer,
    )

    args = build_training_args(
        cfg=cfg, output_dir=output_dir, smoke_steps=options.smoke_steps
    )
    optimizer = build_discriminative_adamw(model, **cfg.optimizer_kwargs(args))
    ddp_print(format_optimizer_groups(optimizer), print_rank=cfg.print_rank)

    callbacks = (
        [] if options.smoke_steps else [
            create_checkpoint_callback(
                cfg=cfg,
                stage1_manifest=stage1_manifest,
                train_count=len(train_dataset),
            )
        ]
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collator,
        optimizers=(optimizer, None),
        callbacks=callbacks,
    )

    try:
        trainer.train(resume_from_checkpoint=resume_dir)

        if options.smoke_steps:
            ddp_print(
                f"✅ {DATASET_LABEL} 冒烟测试通过：{options.smoke_steps} 个优化器步。"
                "没有写入正式 final_weights。",
                print_rank=cfg.print_rank,
            )
            return

        final_path = Path(output_dir) / "final_weights"
        trainer.save_model(str(final_path))

        if trainer.is_world_process_zero():
            processor.save_pretrained(str(final_path))
            save_stage2_sidecars(
                model=model,
                directory=final_path,
                cfg=cfg,
                stage1_manifest=stage1_manifest,
                global_step=int(trainer.state.global_step),
                train_count=len(train_dataset),
            )
            _write_json_atomic(
                final_path / "stage2_full_config.json",
                asdict(cfg),
            )
            ddp_print(
                f"🎉 {DATASET_LABEL} Stage 2 完成：{trainer.state.global_step} steps。"
                f"权重保存至：{final_path}",
                print_rank=cfg.print_rank,
            )

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()