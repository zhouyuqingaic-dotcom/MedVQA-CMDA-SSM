
from pathlib import Path
import json
import csv
import statistics
import torch


# ============================================================
# 1. 基础配置
# ============================================================

EVAL_ROOT = Path(
    "/home/yuqing/Models/CM_DA_SSM/Eval_SLAKE/Stage2_slake"
)

SEEDS = [1024, 2048, 4096]

LAMBDA_INIT = 0.4

# 正式 A3 架构指纹
OFFICIAL_SIGNATURE = "f49f3ea5"

OUTPUT_FILE = (
    Path(__file__).resolve().parent
    / "A3_lambda_from_test.csv"
)


# ============================================================
# 2. 工具函数
# ============================================================

def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_weights(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )


def get_lr_name(test_file):
    """
    目录结构：
    CMDA-DLR_xxx/seed_xxx/run_main/test/leaderboard.json

    parents[3] 对应 CMDA-DLR_xxx。
    """
    return test_file.parents[3].name


def get_test_files(arch_root, seed):
    """
    查找指定 seed 的所有 Test leaderboard。
    """
    pattern = (
        f"from_Stage1_seed_{seed}/"
        f"CMDA-DLR_*/"
        f"seed_{seed}/run_main/"
        f"test/leaderboard.json"
    )

    return sorted(arch_root.glob(pattern))


# ============================================================
# 3. 定位正式 A3 架构目录
# ============================================================

arch_dirs = [
    p for p in EVAL_ROOT.glob("A3_*")
    if (
        p.is_dir()
        and "Pooled1-DeepStack1" in p.name
        and p.name.endswith(
            f"_Sig{OFFICIAL_SIGNATURE}"
        )
    )
]

if len(arch_dirs) != 1:
    raise RuntimeError(
        "正式 A3 架构目录不唯一或不存在。\n"
        f"找到数量: {len(arch_dirs)}\n"
        + "\n".join(str(p) for p in arch_dirs)
    )

arch_root = arch_dirs[0]

print("=" * 70)
print("正式 A3 架构")
print(arch_root)
print("=" * 70)


# ============================================================
# 4. 自动确定正式学习率配置
# ============================================================

print("\n检查 seed 1024 和 4096 的学习率配置...")

ref_1024 = get_test_files(arch_root, 1024)
ref_4096 = get_test_files(arch_root, 4096)

if len(ref_1024) != 1:
    raise RuntimeError(
        f"Seed 1024 找到 {len(ref_1024)} 个 Test 记录，"
        "无法唯一确定学习率配置。"
    )

if len(ref_4096) != 1:
    raise RuntimeError(
        f"Seed 4096 找到 {len(ref_4096)} 个 Test 记录，"
        "无法唯一确定学习率配置。"
    )

lr_1024 = get_lr_name(ref_1024[0])
lr_4096 = get_lr_name(ref_4096[0])

print("\nSeed 1024 LR:")
print(lr_1024)

print("\nSeed 4096 LR:")
print(lr_4096)

if lr_1024 != lr_4096:
    raise RuntimeError(
        "\n错误：1024 与 4096 的学习率配置不一致！"
        "\n请先确定正式实验配置，不能自动混用。"
    )

OFFICIAL_LR = lr_1024

print("\n" + "=" * 70)
print("确认采用统一学习率配置:")
print(OFFICIAL_LR)
print("=" * 70)


# ============================================================
# 5. 提取三个 seed 的 Test checkpoint 和 lambda
# ============================================================

results = []

for seed in SEEDS:

    print("\n" + "=" * 70)
    print(f"A3 Seed {seed}")
    print("=" * 70)

    # 找到此 seed 的全部 Test 记录
    all_test_files = get_test_files(
        arch_root, seed
    )

    print(
        f"发现 Test 记录总数: {len(all_test_files)}"
    )

    # 只保留与正式学习率相同的实验
    test_files = [
        p for p in all_test_files
        if get_lr_name(p) == OFFICIAL_LR
    ]

    print(
        f"学习率匹配的 Test 记录: {len(test_files)}"
    )

    if len(test_files) != 1:

        print("无法唯一确定正式 Test 记录。")

        for file in all_test_files:
            print(
                "候选 LR:",
                get_lr_name(file)
            )
            print("路径:", file)

        print("跳过当前 seed，避免选错实验。")
        continue

    test_file = test_files[0]

    print("\nTest leaderboard:")
    print(test_file)

    # --------------------------------------------------------
    # 5.1 读取 Test leaderboard
    # --------------------------------------------------------

    test_records = read_json(test_file)

    if (
        not isinstance(test_records, list)
        or len(test_records) != 1
    ):
        print(
            "Test leaderboard 不是单条 checkpoint 记录，"
            "跳过该 seed。"
        )
        continue

    record = test_records[0]

    checkpoint_name = record["checkpoint"]
    checkpoint = Path(
        record["checkpoint_path"]
    )

    # --------------------------------------------------------
    # 5.2 检查 checkpoint
    # --------------------------------------------------------

    if not checkpoint.exists():
        print(
            "错误：Checkpoint 不存在:",
            checkpoint
        )
        continue

    if checkpoint.name != checkpoint_name:
        print(
            "错误：Checkpoint 名称与路径不一致。"
        )
        continue

    if arch_root.name not in checkpoint.parts:
        print(
            "错误：Checkpoint 不属于正式 A3 架构。"
        )
        continue

    # --------------------------------------------------------
    # 5.3 核对 Stage 2 manifest
    # --------------------------------------------------------

    manifest_path = (
        checkpoint / "stage2_manifest.json"
    )

    if not manifest_path.exists():
        print(
            "缺少 Stage 2 manifest:",
            manifest_path
        )
        continue

    manifest = read_json(manifest_path)

    if manifest.get("ablation_id") != "A3":
        print("错误：不是 A3 实验。")
        continue

    if int(manifest.get("seed", -1)) != seed:
        print("错误：Seed 不匹配。")
        continue

    if int(
        manifest.get("stage1_seed", -1)
    ) != seed:
        print("错误：Stage 1 Seed 不匹配。")
        continue

    fingerprint = str(
        manifest.get(
            "architecture_fingerprint", ""
        )
    )

    if not fingerprint.startswith(
        OFFICIAL_SIGNATURE
    ):
        print("错误：架构指纹不匹配。")
        continue

    # --------------------------------------------------------
    # 5.4 读取 visual_adapter.pt
    # --------------------------------------------------------

    weights_path = (
        checkpoint / "visual_adapter.pt"
    )

    if not weights_path.exists():
        print(
            "错误：找不到 Visual Adapter 权重:",
            weights_path
        )
        continue

    state = load_weights(weights_path)

    if "lambda_a" not in state:
        print(
            "错误：权重中没有 lambda_a 参数。"
        )
        continue

    lambda_a = torch.as_tensor(
        state["lambda_a"],
        dtype=torch.float32
    ).item()

    learned_lambda = torch.sigmoid(
        torch.tensor(
            lambda_a,
            dtype=torch.float32
        )
    ).item()

    delta_lambda = (
        learned_lambda - LAMBDA_INIT
    )

    # --------------------------------------------------------
    # 5.5 读取 Test summary
    # --------------------------------------------------------

    summary_path = (
        test_file.parent
        / checkpoint_name
        / "summary.json"
    )

    if summary_path.exists():
        summary = read_json(summary_path)
    else:
        summary = {}
        print(
            "注意：没有找到 Test summary.json"
        )

    routing = summary.get("routing", {})

    stream_diagnostics = summary.get(
        "routing_by_stream", {}
    )

    # --------------------------------------------------------
    # 5.6 检查 Validation 与 Test checkpoint 是否一致
    # --------------------------------------------------------

    best_file = (
        test_file.parent.parent
        / "validation"
        / "best_checkpoint.json"
    )

    validation_best = None

    if best_file.exists():

        best = read_json(best_file)

        validation_best = best.get(
            "selected_checkpoint"
        )

        if validation_best != checkpoint_name:
            print(
                "\nWARNING: 当前 Validation 最佳节点"
                "与 Test 实际使用的节点不同。"
            )
            print(
                "Validation best:",
                validation_best
            )
            print(
                "Test checkpoint:",
                checkpoint_name
            )
            print(
                "本次仍以 Test 实际使用节点为准。"
            )

    # --------------------------------------------------------
    # 5.7 获取 Test Accuracy
    # --------------------------------------------------------

    accuracy_fraction = float(
        record["overall_strict_acc"]
    )

    test_accuracy = (
        accuracy_fraction * 100.0
    )

    # --------------------------------------------------------
    # 5.8 汇总结果
    # --------------------------------------------------------

    result = {
        "seed": seed,

        "learning_rate_config": OFFICIAL_LR,

        "test_checkpoint": checkpoint_name,

        "validation_best_now": validation_best,

        "test_accuracy_percent": test_accuracy,

        "lambda_init": LAMBDA_INIT,

        "lambda_a": lambda_a,

        "learned_lambda": learned_lambda,

        "delta_lambda": delta_lambda,

        "test_mean_rho": routing.get(
            "mean_rho"
        ),

        "test_mean_lambda_rho": routing.get(
            "mean_lambda_times_rho"
        ),

        "test_mean_injected_rms": routing.get(
            "mean_injected_residual_rms"
        ),

        "test_mean_lambda_value": routing.get(
            "mean_lambda_value"
        ),
    }

    # 保存各 DeepStack stream 诊断
    for stream_name in [
        "deepstack_0",
        "deepstack_1",
        "deepstack_2"
    ]:

        stream_data = stream_diagnostics.get(
            stream_name, {}
        )

        result[f"{stream_name}_rho"] = (
            stream_data.get("mean_rho")
        )

        result[f"{stream_name}_lambda_rho"] = (
            stream_data.get(
                "mean_lambda_times_rho"
            )
        )

        result[f"{stream_name}_injected_rms"] = (
            stream_data.get(
                "mean_injected_residual_rms"
            )
        )

    results.append(result)

    # --------------------------------------------------------
    # 5.9 输出当前 seed 结果
    # --------------------------------------------------------

    print("\n--- Test Result ---")

    print(
        "Test checkpoint:",
        checkpoint_name
    )

    print(
        f"Test Accuracy: {test_accuracy:.4f}%"
    )

    print(
        f"Raw lambda_a:   {lambda_a:.8f}"
    )

    print(
        f"Learned lambda: {learned_lambda:.8f}"
    )

    print(
        f"Delta lambda:   {delta_lambda:+.8f}"
    )

    print(
        "Mean rho:",
        result["test_mean_rho"]
    )

    print(
        "Mean lambda*rho:",
        result["test_mean_lambda_rho"]
    )

    print(
        "Mean injected RMS:",
        result["test_mean_injected_rms"]
    )

    print("\n--- DeepStack Diagnostics ---")

    for stream_name, data in stream_diagnostics.items():

        print(
            f"{stream_name}: "
            f"lambda={data.get('mean_lambda_value')}, "
            f"rho={data.get('mean_rho')}, "
            f"lambda*rho={data.get('mean_lambda_times_rho')}, "
            f"injected_RMS={data.get('mean_injected_residual_rms')}"
        )


# ============================================================
# 6. 三种子统计汇总
# ============================================================

print("\n" + "=" * 70)
print("A3 LEARNED LAMBDA SUMMARY")
print("=" * 70)

print(
    f"成功提取 {len(results)}/{len(SEEDS)} 个 seed"
)

if results:

    lambda_values = [
        r["learned_lambda"]
        for r in results
    ]

    accuracy_values = [
        r["test_accuracy_percent"]
        for r in results
    ]

    print(
        "Seeds:",
        [r["seed"] for r in results]
    )

    print(
        f"Lambda Mean: "
        f"{statistics.mean(lambda_values):.8f}"
    )

    print(
        f"Test Accuracy Mean: "
        f"{statistics.mean(accuracy_values):.4f}%"
    )

    if len(results) >= 2:

        print(
            f"Lambda SD: "
            f"{statistics.stdev(lambda_values):.8f}"
        )

        print(
            f"Test Accuracy SD: "
            f"{statistics.stdev(accuracy_values):.4f}"
        )

    # --------------------------------------------------------
    # 6.1 保存 CSV
    # --------------------------------------------------------

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCSV saved:")
    print(OUTPUT_FILE)

else:
    print("未提取到有效结果，没有生成 CSV。")


# ============================================================
# 7. 最终状态检查
# ============================================================

if len(results) == len(SEEDS):

    print("\n" + "=" * 70)
    print("SUCCESS: 三个 seed 全部提取完成")
    print("=" * 70)

else:

    print("\n" + "=" * 70)
    print("WARNING: 部分 seed 未成功提取")
    print("请检查对应的学习率配置及输出路径。")
    print("=" * 70)


"""
/home/yuqing/miniconda3/envs/qwen3vl_CM-DA-SSM/bin/python /home/yuqing/RemoteProjects/CM-DA-SSM/other/extract_a3_lambda_from_test.py 
======================================================================
正式 A3 架构
/home/yuqing/Models/CM_DA_SSM/Eval_SLAKE/Stage2_slake/A3_4DSSM-mamba-H4096-R16-S16-C4-E2_Fusion-CMRADF-Cond128-Q64-EtaFixed0p5_LambdaLearnInit0p4_CappedRMS-Clip10-Eps1em06_UpZero1-Pooled1-DeepStack1_LoRA-R64-A128-Drop0p05_BioMedCLIP1_QLoRA-nf4-bfloat16_Sigf49f3ea5
======================================================================

检查 seed 1024 和 4096 的学习率配置...

Seed 1024 LR:
CMDA-DLR_LoRALR1em5_SSMLR3em5_VisualProjLR3em5_CMRADFLR2em5_LambdaLR5em5_VisualNormLR1em5

Seed 4096 LR:
CMDA-DLR_LoRALR1em5_SSMLR3em5_VisualProjLR3em5_CMRADFLR2em5_LambdaLR5em5_VisualNormLR1em5

======================================================================
确认采用统一学习率配置:
CMDA-DLR_LoRALR1em5_SSMLR3em5_VisualProjLR3em5_CMRADFLR2em5_LambdaLR5em5_VisualNormLR1em5
======================================================================

======================================================================
A3 Seed 1024
======================================================================
发现 Test 记录总数: 1
学习率匹配的 Test 记录: 1

Test leaderboard:
/home/yuqing/Models/CM_DA_SSM/Eval_SLAKE/Stage2_slake/A3_4DSSM-mamba-H4096-R16-S16-C4-E2_Fusion-CMRADF-Cond128-Q64-EtaFixed0p5_LambdaLearnInit0p4_CappedRMS-Clip10-Eps1em06_UpZero1-Pooled1-DeepStack1_LoRA-R64-A128-Drop0p05_BioMedCLIP1_QLoRA-nf4-bfloat16_Sigf49f3ea5/from_Stage1_seed_1024/CMDA-DLR_LoRALR1em5_SSMLR3em5_VisualProjLR3em5_CMRADFLR2em5_LambdaLR5em5_VisualNormLR1em5/seed_1024/run_main/test/leaderboard.json

WARNING: 当前 Validation 最佳节点与 Test 实际使用的节点不同。
Validation best: final_weights
Test checkpoint: checkpoint-1750
本次仍以 Test 实际使用节点为准。

--- Test Result ---
Test checkpoint: checkpoint-1750
Test Accuracy: 89.0640%
Raw lambda_a:   -0.40576008
Learned lambda: 0.39992923
Delta lambda:   -0.00007077
Mean rho: 1.3792093420097
Mean lambda*rho: 0.5515861238761617
Mean injected RMS: 0.11022115429399007

--- DeepStack Diagnostics ---
deepstack_0: lambda=0.3999292254447937, rho=2.248435259719291, lambda*rho=0.8992149718822984, injected_RMS=0.07917267875078755
deepstack_1: lambda=0.3999292254447937, rho=3.0911995063196964, lambda*rho=1.2362610242577614, injected_RMS=0.0992423795597715
deepstack_2: lambda=0.3999292254447937, rho=1.8377620340418337, lambda*rho=0.7349747468262005, injected_RMS=0.08922389055733011

======================================================================
A3 Seed 2048
======================================================================
发现 Test 记录总数: 4
学习率匹配的 Test 记录: 1

Test leaderboard:
/home/yuqing/Models/CM_DA_SSM/Eval_SLAKE/Stage2_slake/A3_4DSSM-mamba-H4096-R16-S16-C4-E2_Fusion-CMRADF-Cond128-Q64-EtaFixed0p5_LambdaLearnInit0p4_CappedRMS-Clip10-Eps1em06_UpZero1-Pooled1-DeepStack1_LoRA-R64-A128-Drop0p05_BioMedCLIP1_QLoRA-nf4-bfloat16_Sigf49f3ea5/from_Stage1_seed_2048/CMDA-DLR_LoRALR1em5_SSMLR3em5_VisualProjLR3em5_CMRADFLR2em5_LambdaLR5em5_VisualNormLR1em5/seed_2048/run_main/test/leaderboard.json

--- Test Result ---
Test checkpoint: checkpoint-2250
Test Accuracy: 89.7803%
Raw lambda_a:   -0.40518156
Learned lambda: 0.40006807
Delta lambda:   +0.00006807
Mean rho: 1.495127816596482
Mean lambda*rho: 0.5981529066645146
Mean injected RMS: 0.11025917902588844

--- DeepStack Diagnostics ---
deepstack_0: lambda=0.400068074464798, rho=2.8194767632935314, lambda*rho=1.127982639689084, injected_RMS=0.07919723665788271
deepstack_1: lambda=0.400068074464798, rho=3.2107986630774046, lambda*rho=1.2845380386315228, injected_RMS=0.0992762366596186
deepstack_2: lambda=0.400068074464798, rho=1.8000932897173345, lambda*rho=0.720159856274219, injected_RMS=0.08925498411087844

======================================================================
A3 Seed 4096
======================================================================
发现 Test 记录总数: 1
学习率匹配的 Test 记录: 1

Test leaderboard:
/home/yuqing/Models/CM_DA_SSM/Eval_SLAKE/Stage2_slake/A3_4DSSM-mamba-H4096-R16-S16-C4-E2_Fusion-CMRADF-Cond128-Q64-EtaFixed0p5_LambdaLearnInit0p4_CappedRMS-Clip10-Eps1em06_UpZero1-Pooled1-DeepStack1_LoRA-R64-A128-Drop0p05_BioMedCLIP1_QLoRA-nf4-bfloat16_Sigf49f3ea5/from_Stage1_seed_4096/CMDA-DLR_LoRALR1em5_SSMLR3em5_VisualProjLR3em5_CMRADFLR2em5_LambdaLR5em5_VisualNormLR1em5/seed_4096/run_main/test/leaderboard.json

--- Test Result ---
Test checkpoint: checkpoint-2460
Test Accuracy: 89.6848%
Raw lambda_a:   -0.40633067
Learned lambda: 0.39979228
Delta lambda:   -0.00020772
Mean rho: 1.5374537193444988
Mean lambda*rho: 0.6146621336526796
Mean injected RMS: 0.11018307536570027

--- DeepStack Diagnostics ---
deepstack_0: lambda=0.39979228377342224, rho=2.447001910653702, lambda*rho=0.9782924822581718, injected_RMS=0.079144616704701
deepstack_1: lambda=0.39979228377342224, rho=3.549015635861139, lambda*rho=1.4188690662085104, injected_RMS=0.09920595219463765
deepstack_2: lambda=0.39979228377342224, rho=1.6620170981858955, lambda*rho=0.6644616113542157, injected_RMS=0.0891938895492351

======================================================================
A3 LEARNED LAMBDA SUMMARY
======================================================================
成功提取 3/3 个 seed
Seeds: [1024, 2048, 4096]
Lambda Mean: 0.39992986
Test Accuracy Mean: 89.5097%
Lambda SD: 0.00013790
Test Accuracy SD: 0.3889

CSV saved:
/home/yuqing/RemoteProjects/CM-DA-SSM/other/A3_lambda_from_test.csv

======================================================================
SUCCESS: 三个 seed 全部提取完成
======================================================================

Process finished with exit code 0

"""