
from pathlib import Path
import json
import csv
import statistics
import torch

# 与项目配置中的 eval_output_root 一致
EVAL_ROOT = Path(
    "/home/yuqing/Models/CM_DA_SSM/Eval_SLAKE"
)

SEEDS = [1024, 2048, 4096]
INIT_LAMBDA = 0.4


def load_torch(path):
    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        return torch.load(path, map_location="cpu")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# 1. 查找三个 seed 的最佳 checkpoint
found = {seed: [] for seed in SEEDS}

for best_file in EVAL_ROOT.rglob("best_checkpoint.json"):

    meta = read_json(best_file)

    if meta.get("ablation_id") != "A3":
        continue

    if meta.get("run_tag") != "main":
        continue

    seed = int(meta["seed"])

    if seed not in SEEDS:
        continue

    if int(meta["stage1_seed"]) != seed:
        continue

    ckpt = Path(meta["selected_checkpoint_path"])

    if not ckpt.is_dir():
        print("Checkpoint 不存在:", ckpt)
        continue

    manifest_file = ckpt / "stage2_manifest.json"

    if not manifest_file.exists():
        continue

    manifest = read_json(manifest_file)

    if manifest.get("ablation_id") != "A3":
        continue

    if int(manifest["seed"]) != seed:
        continue

    if manifest.get("architecture_fingerprint") != meta.get(
        "architecture_fingerprint"
    ):
        continue

    found[seed].append((best_file, meta, ckpt))


# 2. 提取真实 lambda 和 Validation 诊断
results = []

for seed in SEEDS:

    candidates = found[seed]

    if len(candidates) != 1:
        print(
            f"Seed {seed}: 找到 {len(candidates)} 个匹配结果，"
            "请检查是否有重复评测目录。"
        )
        continue

    best_file, meta, ckpt = candidates[0]

    adapter_file = ckpt / "visual_adapter.pt"

    state = load_torch(adapter_file)

    if "lambda_a" not in state:
        raise KeyError(
            f"{adapter_file} 中没有找到 lambda_a"
        )

    # 3. 从训练权重直接计算真实 lambda
    lambda_a = torch.as_tensor(
        state["lambda_a"],
        dtype=torch.float32
    ).item()

    learned_lambda = torch.sigmoid(
        torch.tensor(lambda_a)
    ).item()

    # 4. 读取现有 Validation summary
    summary_file = (
        best_file.parent
        / meta["selected_checkpoint"]
        / "summary.json"
    )

    summary = (
        read_json(summary_file)
        if summary_file.exists()
        else {}
    )

    routing = summary.get("routing", {})

    row = {
        "seed": seed,
        "checkpoint": ckpt.name,
        "lambda_a": lambda_a,
        "learned_lambda": learned_lambda,
        "lambda_change": learned_lambda - INIT_LAMBDA,

        "mean_lambda_value": routing.get(
            "mean_lambda_value"
        ),
        "mean_rho": routing.get(
            "mean_rho"
        ),
        "mean_lambda_times_rho": routing.get(
            "mean_lambda_times_rho"
        ),
        "mean_injected_residual_rms": routing.get(
            "mean_injected_residual_rms"
        ),
    }

    results.append(row)

    print("\n" + "=" * 55)
    print(f"A3 Seed {seed}")
    print("=" * 55)

    print("Best checkpoint:", ckpt.name)
    print(f"Raw lambda_a:    {lambda_a:.8f}")
    print(f"Learned lambda:  {learned_lambda:.8f}")
    print(
        f"Change from 0.4: "
        f"{learned_lambda - INIT_LAMBDA:+.8f}"
    )

    print(
        "Validation mean rho:",
        row["mean_rho"]
    )
    print(
        "Validation mean lambda*rho:",
        row["mean_lambda_times_rho"]
    )
    print(
        "Validation injected residual RMS:",
        row["mean_injected_residual_rms"]
    )

    # DeepStack 三条流的诊断
    for name, data in summary.get(
        "routing_by_stream", {}
    ).items():

        print(
            f"{name}: "
            f"lambda={data.get('mean_lambda_value')}, "
            f"rho={data.get('mean_rho')}, "
            f"lambda*rho={data.get('mean_lambda_times_rho')}, "
            f"injected_RMS={data.get('mean_injected_residual_rms')}"
        )

    # 检查 checkpoint 与 Validation summary 是否一致
    summary_lambda = row["mean_lambda_value"]

    if (
        summary_lambda is not None
        and abs(summary_lambda - learned_lambda) > 1e-5
    ):
        print("WARNING: lambda 与 Validation summary 不一致！")


# 5. 汇总三个 seed
if results:

    values = [
        r["learned_lambda"]
        for r in results
    ]

    print("\n" + "=" * 55)
    print("A3 LEARNED LAMBDA SUMMARY")
    print("=" * 55)

    print("Seeds:", [r["seed"] for r in results])

    print(
        f"Mean lambda: {statistics.mean(values):.8f}"
    )

    if len(values) >= 2:
        print(
            f"SD lambda:   {statistics.stdev(values):.8f}"
        )

    # 6. 保存 CSV
    output = Path("A3_lambda_diagnostics.csv")

    with open(
        output,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\nCSV saved:", output.resolve())

if len(results) != len(SEEDS):
    print("\n注意：并非三个 seed 都成功提取，请检查上面的提示。")





"""
/home/yuqing/miniconda3/envs/qwen3vl_CM-DA-SSM/bin/python /home/yuqing/RemoteProjects/CM-DA-SSM/other/extract_a3_lambda.py 

=======================================================
A3 Seed 1024
=======================================================
Best checkpoint: final_weights
Raw lambda_a:    -0.40543693
Learned lambda:  0.40000680
Change from 0.4: +0.00000680
Validation mean rho: 1.3957392780368472
Validation mean lambda*rho: 0.5583051202914506
Validation injected residual RMS: 0.11087002401808548
deepstack_0: lambda=0.4000067412853241, rho=2.2742837715171644, lambda*rho=0.9097288402026785, injected_RMS=0.07881107533784523
deepstack_1: lambda=0.4000067412853241, rho=3.1102304836862027, lambda*rho=1.2441131604255944, injected_RMS=0.09911534805676095
deepstack_2: lambda=0.4000067412853241, rho=1.862497643211332, lambda*rho=0.7450116129125608, injected_RMS=0.089176062737663
Seed 2048: 找到 5 个匹配结果，请检查是否有重复评测目录。

=======================================================
A3 Seed 4096
=======================================================
Best checkpoint: checkpoint-2460
Raw lambda_a:    -0.40633067
Learned lambda:  0.39979228
Change from 0.4: -0.00020772
Validation mean rho: 1.5425504957170018
Validation mean lambda*rho: 0.6166997855185229
Validation injected residual RMS: 0.1108102684733185
deepstack_0: lambda=0.39979228377342224, rho=2.4332053148502277, lambda*rho=0.9727767097136003, injected_RMS=0.07876805063086842
deepstack_1: lambda=0.39979228377342224, rho=3.5411643869482714, lambda*rho=1.4157301974751622, injected_RMS=0.09905989472357189
deepstack_2: lambda=0.39979228377342224, rho=1.6550792143309667, lambda*rho=0.661687898923299, injected_RMS=0.08912890976656046

=======================================================
A3 LEARNED LAMBDA SUMMARY
=======================================================
Seeds: [1024, 4096]
Mean lambda: 0.39989954
SD lambda:   0.00015169

CSV saved: /home/yuqing/RemoteProjects/CM-DA-SSM/other/A3_lambda_diagnostics.csv

注意：并非三个 seed 都成功提取，请检查上面的提示。

Process finished with exit code 0

"""