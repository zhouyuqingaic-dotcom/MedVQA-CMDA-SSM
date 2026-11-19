"""CM-DA-SSM · VQA-RAD Stage 2 Test 配置。

VQA-RAD 没有官方验证集，因此直接在官方测试集 (test_official.jsonl) 上评测：
  * 继承真实的五组消融 Stage2TrainConfig；
  * 评测严格使用该组 Stage 2 的权重目录和 Stage 1 来源；
  * 默认评测全部完整 checkpoint-* 和 final_weights（也可开启 eval_final_weights_only）。

运行参数：
  --ablation_id A3 --seed 2048 --stage1_seed 2048
  --run_tag main --stage1_run_tag main
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from config.vqa_rad.stage2_train_config_vqa_rad import (
    Stage2TrainConfig,
)


@dataclass
class Stage2EvalConfig(Stage2TrainConfig):
    """与 Stage 2 正式训练共享所有架构、路径和消融参数。"""

    # False：在 Test 上评测全部完整 checkpoint-* 和 final_weights；
    # True：仅评测 final_weights。
    eval_final_weights_only: bool = False

    # 不覆盖训练 seed / stage1_seed / ablation_id，继承训练配置的 CLI。
    eval_output_root: str = "/home/yuqing/Models/CM_DA_SSM/Eval_VQA_RAD"

    # 保持原 LLM Judge 评测协议。
    # strict_only=True 可进行纯本地字符串匹配冒烟测试，
    # 但它与 LLM Judge 的正式 Overall 指标不可直接比较。
    strict_only: bool = False
    max_new_tokens: int = 64
    do_sample: bool = False
    temperature: float = 0.0
    per_device_eval_batch_size: int = 4
    dataloader_num_workers: int = 4

    stage2_run_dir: str = field(init=False)
    eval_run_dir: str = field(init=False)
    test_output_dir: str = field(init=False)
    best_checkpoint_path: str = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()

        self.stage2_run_dir = self.output_dir

        # 保留相对于 output_root 的完整实验层级，避免不同架构 / LR / seed
        # 下的 run_main 相互覆盖。
        relative_run_dir = os.path.relpath(
            self.stage2_run_dir, self.output_root,
        )
        if relative_run_dir.startswith("..") or os.path.isabs(relative_run_dir):
            raise ValueError("Stage 2 训练目录不能位于 output_root 外。")

        self.eval_run_dir = os.path.join(
            self.eval_output_root,
            relative_run_dir,
        )
        self.test_output_dir = os.path.join(
            self.eval_run_dir, "test",
        )
        self.best_checkpoint_path = os.path.join(
            self.test_output_dir, "best_checkpoint.json",
        )

        # Eval 不应覆盖继承来的 self.output_dir：仍表示 Stage 2 训练目录。