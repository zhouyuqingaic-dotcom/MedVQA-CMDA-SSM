# CM-DA-SSM: Cross-Modal Direction-Adaptive State-Space Adapters for Multi-Stream Medical Visual Question Answering

<p align="center">
  <img src="https://img.shields.io/badge/Backbone-Qwen3--VL--8B--Instruct-blue" alt="Backbone"/>
  <img src="https://img.shields.io/badge/Conditioner-BiomedCLIP-green" alt="BiomedCLIP"/>
  <img src="https://img.shields.io/badge/Adapter-+4.17M%20Params%20(0.046%25)-orange" alt="Adapter Params"/>
  <img src="https://img.shields.io/badge/PEFT-QLoRA%20(nf4%2Bbf16)%20%2B%204D--SSM-purple" alt="PEFT"/>
  <img src="https://img.shields.io/badge/Benchmarks-SLAKE%20%7C%20VQA--Med%2019%2F21%20%7C%20VQA--RAD-teal" alt="Benchmarks"/>
</p>

Official implementation of **CM-DA-SSM** (*Cross-Modal Direction-Adaptive State-Space Model*), a lightweight, parameter-shared multi-stream visual adapter for adapting frozen hierarchical Multimodal Large Language Models (MLLMs) to Medical Visual Question Answering (Med-VQA).

<p align="center">
  <img src="figures/fig0_intro_teaser.png" width="100%" alt="CM-DA-SSM Motivation and Four-Benchmark Summary (Fig. 1 / Graphical Abstract)"/>
</p>

---

## Highlights

- **Full 4-Stream Visual Coverage at Zero Extra Parameter Cost**: A single shared, zero-initialized visual adapter (**`4.17M` trainable parameters**, `+0.046%` of total model parameters) sequentially adapts all four post-merger visual streams of `Qwen3-VL-8B-Instruct`—top-level `pooler_output` plus intermediate `deepstack_0/1/2` (Vision Encoder Blocks 8, 16, and 24 → injected after LLM Decoder Layers 0, 1, and 2)—gaining **`+1.38 pp` LLM Judge (`+1.24 pp` Exact Match)** over pooled-only adaptation with **0 extra parameters**.
- **Linear-Time Four-Directional Selective SSM (`4D-SSM`)**: Scans per-image isolated 2D visual grids along four complementary anatomical trajectories (**RF**, **RR**, **CF**, **CR**) inside a compact `256`-D bottleneck ($R=16$) with zero cross-image hidden-state leakage.
- **Single-Pass BiomedCLIP-Conditioned Routing (`CM-RADF`)**: Runs frozen `BiomedCLIP` (`eval()` mode) **once per image–question pair** and broadcasts $(v, t) \in \mathbb{R}^{512}$ across all four streams to dynamically fuse directional trajectories at both image and token levels ($\eta = 0.5$).
- **Parameter-Free FP32 Capped RMS Calibration**: Automatically anchors every stream's injected residual proportionally to **`40.0%`** of that stream's own native feature scale ($\operatorname{RMS}_\epsilon(\lambda \rho_k R_k) \approx \lambda \cdot \operatorname{RMS}_\epsilon(X_k)$), eliminating cross-stream scale drift (`19%–36%` without calibration, **`+1.38 pp` Judge / `+1.29 pp` Exact Match** at 0 extra parameters).
- **Consistent 4-Benchmark × 3-Seed Gains**: Outperforms identically trained language-only QLoRA (`A0`) simultaneously on deterministic zero-LLM **Exact Match**, **BLEU-1**, and semantic **LLM Judge** across **SLAKE**, **VQA-Med 2019**, **VQA-Med 2021**, and **VQA-RAD** (`11` wins, `1` tie, `0` losses on Judge), cutting SLAKE cross-seed SD by `81%–85%` and suppressing late-epoch overfitting on VQA-RAD (`+2.59 pp` Judge / `+2.29 pp` Exact).

---

## Architecture Overview

### 1. Multi-Stream Visual Adaptation Across Frozen `Qwen3-VL-8B`

<p align="center">
  <img src="figures/fig1_framework_overview.png" width="100%" alt="CM-DA-SSM Multi-Stream Framework Overview"/>
</p>

### 2. Zoomed-In Three-Stage Shared Visual Adapter

<p align="center">
  <img src="figures/fig2_adapter_detail.png" width="100%" alt="CM-DA-SSM Three-Stage Shared Adapter Detail"/>
</p>

### Trainable Parameter Budget

| Component | Trainable Params | Share of Visual Adapter | Stage 1 LR (MIMIC-CXR) | Stage 2 LR (SLAKE / Cross-DS) |
|---|---:|---:|---:|---:|
| Language-Side LoRA (`r=64, α=128`) | `174,587,904` | — (Baseline `A0`) | `2e-5` | `1e-5` / `1e-5` |
| **4D-SSM** (4 independent Mamba blocks, `S=16, C=4, E=2`) | `1,751,040` | `42.04%` | `1e-4` | `3e-5` / `3e-5` |
| **Shared Down / Up Projections** (`4096 ↔ 256`, zero-init Up) | `2,101,248` | `50.44%` | `1e-4` | `3e-5` / `3e-5` |
| **Global–Local CM-RADF** (`2049 → 128 → 64`, keys, dir. emb.) | `303,680` | `7.29%` | `5e-5` | `2e-5` / `2e-5` |
| **Visual LayerNorms** (`LN_in`, `LN_dir`, `LN_fuse`, `LN_cond`) | `9,472` | `0.23%` | `2e-5` | `1e-5` / `1e-5` |
| **Learnable Residual Scale** ($\lambda_a$, $\lambda = \sigma(\lambda_a)$, init `0.4`) | `1` | `<0.01%` | `5e-5` | `5e-5` / `2e-5` |
| **Total Visual Adapter Increment (`A3 − A0`)** | **`4,165,441`** | **`100.00%`** | — | — |
| **Total Trainable (`A3` Full Model)** | **`178,753,345`** | **`1.9553%` of 9.14B** | — | — |

---

## Main Experimental Results

All multi-seed runs are evaluated across **3 independent random seeds (`1024`, `2048`, `4096`)** under strict zero-leakage protocols (`Val-selected → Test` on SLAKE and VQA-Med 2019/2021; pre-specified terminal `final_weights` on VQA-RAD) with deterministic greedy decoding (`do_sample=False`) and dual-track reporting (zero-LLM **Exact Match** & **BLEU-1** separated from semantic **LLM Judge**, `api_fail=0`, `parse_fail=0`).

### Cross-Dataset Main Comparison (`A0` vs. `A3`)

| Benchmark (Protocol) | Model | Exact Match (C / O) | BLEU-1 | LLM Judge (C / O) | Δ Exact / BLEU-1 / Judge | Seed W–T–L (Judge) |
|---|---|---:|---:|---:|---|---|
| **SLAKE** ($N=2094$, Val→Test) | `A0`<br>**`A3`** | `86.39 ± 0.48` (`88.76` / `84.82`)<br>**`88.08 ± 0.07`** (`90.35` / `86.57`) | `88.24 ± 0.47`<br>**`89.83 ± 0.08`** | `88.05 ± 0.62` (`88.76` / `87.57`)<br>**`89.80 ± 0.12`** (`90.35` / `89.43`) | **`+1.69` / `+1.59` / `+1.75 pp`**<br>(SD reduced `81%–85%`) | **3–0–0** |
| **VQA-Med 2019** ($N=500$, Val→Test) | `A0`<br>**`A3`** | `62.00 ± 0.53` (`81.25` / `59.17`)<br>**`62.60 ± 0.35`** (`84.38` / `59.40`) | `64.06 ± 0.46`<br>**`64.60 ± 0.41`** | `64.47 ± 0.61` (`81.25` / `62.00`)<br>**`64.87 ± 0.23`** (`84.38` / `62.00`) | **`+0.60` / `+0.54` / `+0.40 pp`**<br>(Closed `+3.13 pp`) | **2–1–0** |
| **VQA-Med 2021** ($N=500$, Val→Test) | `A0`<br>**`A3`** | `10.07 ± 1.80` (All Open)<br>**`10.73 ± 0.83`** (All Open) | `12.66 ± 1.75`<br>**`13.27 ± 0.85`** | `13.53 ± 1.50` (All Open)<br>**`15.07 ± 1.30`** (All Open) | **`+0.67` / `+0.61` / `+1.53 pp`**<br>(Exact SD reduced `54%`) | **3–0–0** |
| **VQA-RAD** ($N=451$, `final_weights`) | `A0`<br>**`A3`** | `53.51 ± 1.86` (`73.65` / `22.91`)<br>**`55.80 ± 1.26`** (`76.10` / `24.95`) | `57.52 ± 1.71`<br>**`59.25 ± 1.07`** | `60.24 ± 1.30` (`73.65` / `39.85`)<br>**`62.82 ± 1.57`** (`76.10` / `42.64`) | **`+2.29` / `+1.73` / `+2.59 pp`**<br>(Closed `+2.45`, Open `+2.79`) | **3–0–0** |

### Component Ablations on SLAKE (`Val-selected → Test`)

| Variant | Seeds | 4D-SSM | CM-RADF | Capped RMS | $\lambda$ | Test Exact Match | Test BLEU-1 | Test LLM Judge | Controlled Δ (Exact / Judge) |
|---|---:|:---:|:---:|:---:|:---:|---:|---:|---:|---|
| `A0` (LoRA-Only) | 3 | ✗ | ✗ | ✗ | — | `86.39 ± 0.48` | `88.24 ± 0.47` | `88.05 ± 0.62` | Baseline |
| `A2` (Fixed $\lambda=0.4$) | 3 | ✓ | ✓ | ✓ | Fixed `0.4` | `87.68 ± 0.37` | `89.44 ± 0.35` | `89.35 ± 0.43` | `+1.29` / `+1.30 pp` vs. `A0` |
| **`A3` (Full CM-DA-SSM)** | 3 | ✓ | ✓ | ✓ | Learn (`0.4`) | **`88.08 ± 0.07`** | **`89.83 ± 0.08`** | **`89.80 ± 0.12`** | **`+1.69` / `+1.75 pp`** vs. `A0` |
| `A1` (Uniform `1/4`, `s2048`) | 1 | ✓ | Uniform | ✓ | Fixed `0.4` | `87.82` | `89.54` | `89.26` | `+1.53` / `+1.38 pp` vs. `A0 (s2048)` |
| `A3-NoRMS` ($\rho \equiv 1$, `s2048`) | 1 | ✓ | ✓ | ✗ | Learn (`0.4`) | `86.77` | `88.60` | `88.40` | `−1.29` / `−1.38 pp` vs. `A3 (s2048)` |

---

## Mechanistic Diagnostics & Visual Evidence

### Proportional Multi-Stream Scale Anchoring vs. Uncalibrated Drift
<p align="center">
  <img src="figures/fig3_stream_calibration.png" width="100%" alt="Per-Stream Capped RMS Calibration and Routing Entropy"/>
</p>

### Overfitting Resistance on Low-Resource VQA-RAD (10-Epoch Trajectory)
<p align="center">
  <img src="figures/fig4_vqarad_trajectory.png" width="100%" alt="VQA-RAD 10-Epoch Training Trajectory"/>
</p>

### Cross-Modality Qualitative Cases & Same-Image, Different-Question Routing Shifts
<p align="center">
  <img src="figures/fig5_qualitative_cases.png" width="100%" alt="Qualitative Multi-Modality Case Studies"/>
</p>
<p align="center">
  <img src="figures/fig6_routing_specialization.png" width="100%" alt="Stream Directional Specialization and Same-Image Different-Question Shifts"/>
</p>

---

## Repository Structure

```text
CM-DA-SSM/
├── config/
│   ├── cm_da_ssm/
│   │   └── ablation_config.py               # Locked A0 / A1 / A2 / A3 / A3-NoRMS definitions & fingerprints
│   ├── stage1_train_config_mimic_cxr.py     # Stage 1 MIMIC-CXR 160k alignment configuration
│   ├── slake/                               # Stage 2 train & eval configs (locked T2.5 recipe)
│   ├── vqa_med_2019/                        # Stage 2 train & eval configs
│   ├── vqa_med_2021/                        # Stage 2 train & eval configs
│   ├── vqa_rad/                             # Stage 2 train & eval configs (10 epochs, final_weights)
│   └── LLM_config.py                        # DeepSeek semantic judge prompt & API configuration
├── utils/
│   ├── qwen3vl/
│   │   ├── qwen3_vl_8B_cm_da_ssm_visual_adapter.py   # Shared multi-stream adapter & FP32 Capped RMS
│   │   ├── qwen3_vl_8B_four_directional_ssm.py       # 4D-SSM (RF/RR/CF/CR per-image isolated Mamba)
│   │   ├── qwen3_vl_8B_global_local_cm_radf.py       # Global–Local CM-RADF router (2049->128->64)
│   │   ├── qwen3_vl_8B_cm_da_ssm_lora_wrapper.py     # Qwen3-VL-8B + QLoRA + 4-stream visual hook wrapper
│   │   └── qwen3_vl_8B_quant_loader.py               # 4-bit NF4 + BF16 quantized backbone loader
│   ├── biomedclip/
│   │   └── biomed_clip_loader.py            # Frozen BiomedCLIP loader (strict eval() mode)
│   ├── training/
│   │   ├── discriminative_optimizer.py      # 6-group discriminative AdamW (no_decay for bias/norm/λ)
│   │   └── stage1_checkpoint_utils.py       # Strict Stage 1 -> Stage 2 weight inheritance verification
│   ├── data_tools/                          # Dataset-specific train & eval collators
│   └── ddp/ddp_utils.py                     # DistributedDataParallel utilities
├── datas/                                   # PyTorch Dataset classes (MIMIC-CXR, SLAKE, VQA-Med 19/21, VQA-RAD)
├── training/
│   ├── stage1_trainer_mimic_cxr.py          # Stage 1 medical alignment trainer (anti-leakage instruction)
│   ├── stage2_trainer_slake.py              # Stage 2 SLAKE trainer
│   ├── stage2_trainer_vqa_med_2019.py       # Stage 2 VQA-Med 2019 trainer
│   ├── stage2_trainer_vqa_med_2021.py       # Stage 2 VQA-Med 2021 trainer
│   └── stage2_trainer_vqa_rad.py            # Stage 2 VQA-RAD trainer
├── evaling/
│   ├── stage2_validate_checkpoints_*.py     # Validation checkpoint sweep (strict Val-selected protocol)
│   └── stage2_test_checkpoints_*.py         # Held-out test evaluation (Exact / BLEU-1 / DeepSeek Judge)
├── LLM_api/                                 # Deterministic (temperature=0.0) DeepSeek judge client & prompts
├── other/
│   ├── generate_mimic_cxr_cache_subset_same_format.py  # Fixed 160k MIMIC-CXR subset generator
│   ├── lambda_intervention_slake.py         # Fixed-weight counterfactual intervention on learnable λ
│   └── extract_a3_lambda_from_test.py       # Per-stream RMS & learned λ diagnostics extractor
└── figures/                                 # Publication figures (Fig. 1–7; fig0_intro_teaser.png = Fig. 1 / Graphical Abstract)
```

---

## Installation & Prerequisites

### 1. Environment Setup
Recommended environment: **Linux, Python 3.10+, CUDA 12.x, 4× 24GB+ GPUs** for Stage 1 / Stage 2 DDP training (1× 24GB GPU suffices for evaluation and inference).

```bash
conda create -n cm_da_ssm python=3.10 -y
conda activate cm_da_ssm

# Core dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate peft bitsandbytes open_clip_torch
pip install causal-conv1d mamba-ssm
pip install pillow numpy tqdm requests
```

### 2. Pretrained Models & Datasets
1. **Frozen Backbones**:
   - [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
   - [`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
2. **Public Datasets**:
   - **Stage 1**: [MIMIC-CXR](https://physionet.org/content/mimic-cxr/2.0.0/) (fixed 160,000-sample subset generated via `other/generate_mimic_cxr_cache_subset_same_format.py`, conditioned on a fixed report-generation instruction to prevent target leakage).
   - **Stage 2**: [SLAKE 1.0](https://www.med-vqa.com/slake/), [VQA-Med 2019](https://www.imageclef.org/2019/medical/vqa), [VQA-Med 2021](https://www.imageclef.org/2021/medical/vqa), and [VQA-RAD](https://osf.io/89kps/).
3. **Configuration Paths**:
   - Update local model/dataset root paths in `config/stage1_train_config_mimic_cxr.py` and `config/<dataset>/stage2_{train,eval}_config_<dataset>.py`.
   - Select the desired ablation (`A0`, `A1`, `A2`, `A3`, `A3-NoRMS`) and random seed (`1024`, `2048`, `4096`) in the corresponding config files.
   - *(Optional for semantic LLM Judge)* Configure your DeepSeek API key in `config/LLM_config.py` (or pass `--strict_only` during evaluation to run 100% deterministic zero-LLM Exact Match & BLEU-1 without any external API).

---

## Reproducing Experiments

### Step 1: Configuration & Data Sanity Checks (CPU / Single-Process)
```bash
python training/stage1_trainer_mimic_cxr.py --check_config_only
python training/stage2_trainer_slake.py --check_config_only
python training/stage2_trainer_slake.py --check_data_only
```

### Step 2: Stage 1 Medical Alignment (MIMIC-CXR 160k, 4 GPUs)
```bash
torchrun --nproc_per_node=4 training/stage1_trainer_mimic_cxr.py
```

### Step 3: Stage 2 Downstream Med-VQA Fine-Tuning (4 GPUs)
Each Stage 2 run strictly inherits the matching ablation & seed checkpoint from Stage 1 (`strict=True`).
```bash
# SLAKE (T2.5 recipe: 4 epochs / 2,460 steps, global batch = 16)
torchrun --nproc_per_node=4 training/stage2_trainer_slake.py

# Cross-dataset transfers (reusing Stage 1 weights)
torchrun --nproc_per_node=4 training/stage2_trainer_vqa_med_2019.py
torchrun --nproc_per_node=4 training/stage2_trainer_vqa_med_2021.py
torchrun --nproc_per_node=4 training/stage2_trainer_vqa_rad.py
```

### Step 4: Zero-Leakage Validation Selection & Held-Out Test Evaluation
```bash
# 1) Sweep validation checkpoints to lock best_checkpoint.json (SLAKE / VQA-Med 2019 / VQA-Med 2021)
python evaling/stage2_validate_checkpoints_slake.py
python evaling/stage2_validate_checkpoints_vqa_med_2019.py
python evaling/stage2_validate_checkpoints_vqa_med_2021.py

# 2) Evaluate the single Val-selected checkpoint on held-out Test
python evaling/stage2_test_checkpoints_slake.py
python evaling/stage2_test_checkpoints_vqa_med_2019.py
python evaling/stage2_test_checkpoints_vqa_med_2021.py

# 3) VQA-RAD (no official Val split): evaluate pre-specified terminal final_weights
python evaling/stage2_test_checkpoints_vqa_rad.py --final_weights_only

# Tip: add --strict_only to any evaluation script for 100% zero-LLM deterministic Exact Match evaluation.
```

### Step 5: Fixed-Weight Counterfactual Intervention on Learnable $\lambda$
Reproduces the exact 6,297-evaluation counterfactual intervention (Learned $\lambda$ vs. Forced $\lambda=0.4$ vs. Repeat Control) on SLAKE Validation:
```bash
python other/lambda_intervention_slake.py \
  --seed 2048 \
  --stage1_seed 2048 \
  --checkpoint checkpoint-2250 \
  --repeat_control
```

---

## Citation

If you find this code or paper useful in your research, please consider citing:

```bibtex
@article{zhou2026cmdassm,
  title   = {CM-DA-SSM: Cross-Modal Direction-Adaptive State-Space Adapters for Multi-Stream Medical Visual Question Answering},
  author  = {Zhou, Yuqing and Xu, Pengfei and Sun, Qihui and Yan, Feng},
  journal = {Preprint submitted to Elsevier},
  year    = {2026}
}
```

## Acknowledgements

This codebase builds upon [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [BiomedCLIP](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224), [Mamba](https://github.com/state-spaces/mamba), and [PEFT / QLoRA](https://github.com/huggingface/peft). We thank the authors of MIMIC-CXR, SLAKE, VQA-Med 2019/2021, and VQA-RAD for making their datasets publicly available for research.
