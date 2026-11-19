#!/usr/bin/env python3
"""CM-DA-SSM · VQA-Med 2021 Train/Eval Collator 单元测试（覆盖 A0 / A1 / A3）。"""

from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datas.vqa_med_2021_datasets import VQAMED2021Dataset
from utils.data_tools.collator.vqa_med_2021.vqa_med_2021_eval_collator import (
    VQAMED2021EvalCollator,
)
from utils.data_tools.collator.vqa_med_2021.vqa_med_2021_train_collator import (
    VQAMED2021TrainCollator,
)


class FakeTokenizer:
    def __init__(self, padding_side: str) -> None:
        self.padding_side = padding_side
        self.pad_token_id = 0


class FakeProcessor:
    def __init__(self, padding_side: str) -> None:
        self.tokenizer = FakeTokenizer(padding_side=padding_side)
        self._vocab: dict[str, int] = {"<pad>": 0}
        self.call_records: list[dict[str, Any]] = []

    @staticmethod
    def _extract_text(content: Sequence[dict[str, Any]]) -> str:
        return " ".join(
            str(item.get("text", "")) for item in content if item.get("type") == "text"
        ).strip()

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        pieces: list[str] = []
        for message in messages:
            role = str(message.get("role", "")).strip()
            content = message.get("content", [])
            if role == "user":
                pieces.extend(["<user>", "<image>", self._extract_text(content)])
            elif role == "assistant":
                pieces.extend(["<assistant>", self._extract_text(content)])
        if add_generation_prompt:
            pieces.append("<assistant>")
        return " ".join(p for p in pieces if p)

    def _encode(self, text: str) -> list[int]:
        ids = []
        for token in re.findall(r"<[^>]+>|\S+", text):
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)
            ids.append(self._vocab[token])
        return ids

    def __call__(
        self,
        *,
        text: Sequence[str],
        images: Sequence[Image.Image],
        return_tensors: str,
        padding: bool,
    ) -> dict[str, torch.Tensor]:
        sequences = [self._encode(item) for item in text]
        max_len = max(len(s) for s in sequences)
        input_ids = torch.zeros((len(sequences), max_len), dtype=torch.long)
        attention_mask = torch.zeros((len(sequences), max_len), dtype=torch.long)
        for i, seq in enumerate(sequences):
            start = 0 if self.tokenizer.padding_side == "right" else max_len - len(seq)
            input_ids[i, start : start + len(seq)] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, start : start + len(seq)] = 1
        self.call_records.append(
            {
                "texts": list(text),
                "image_sizes": [img.size for img in images],
                "attention_mask": attention_mask.clone(),
            }
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": torch.zeros((len(images), 3, 4, 4)),
        }


class FakeBioMedTransform:
    def __init__(self) -> None:
        self.image_sizes: list[tuple[int, int]] = []

    def __call__(self, image: Image.Image) -> torch.Tensor:
        self.image_sizes.append(image.size)
        return torch.ones((3, 8, 8), dtype=torch.float32)


class FakeBioMedTokenizer:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, questions: Sequence[str]) -> torch.Tensor:
        self.calls.append([str(q) for q in questions])
        return torch.ones((len(questions), 8), dtype=torch.long)


def make_cfg(*, enable_visual_adapter: bool, requires_biomedclip: bool) -> SimpleNamespace:
    return SimpleNamespace(
        vqa_med_2021_max_size=64,
        vqa_med_2021_instruction_suffix="QWEN_ONLY_INSTRUCTION: answer briefly.",
        enable_visual_adapter=enable_visual_adapter,
        requires_biomedclip=requires_biomedclip,
        biomed_condition_text_mode="question",
    )


class TestVQAMED2021Collators(unittest.TestCase):
    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        root = Path(self._temp_dir.name)
        img_dir = root / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        large = img_dir / "synpic_large.jpg"
        small = img_dir / "synpic_small.jpg"
        Image.new("RGB", (160, 80), color=(255, 0, 0)).save(large)
        Image.new("RGB", (40, 50), color=(0, 255, 0)).save(small)

        train_jsonl = root / "train.jsonl"
        test_jsonl = root / "test.jsonl"
        train_jsonl.write_text(
            "\n".join([
                json.dumps({
                    "index": 0, "split": "train", "image_id": "synpic_large",
                    "image_name": "synpic_large.jpg", "image_path": str(large),
                    "question": "is this image normal?", "answer": "yes",
                    "references": ["yes"], "answer_type": "CLOSED",
                }),
                json.dumps({
                    "index": 1, "split": "train", "image_id": "synpic_small",
                    "image_name": "synpic_small.jpg", "image_path": str(small),
                    "question": "what abnormality is seen?", "answer": "carcinoma, small cell.",
                    "references": ["carcinoma, small cell."], "answer_type": "OPEN",
                }),
            ]) + "\n",
            encoding="utf-8",
        )
        test_jsonl.write_text(
            "\n".join([
                json.dumps({
                    "index": 0, "split": "test", "image_id": "synpic_large",
                    "image_name": "synpic_large.jpg", "image_path": str(large),
                    "question": "what is the primary abnormality?",
                    "answer": "avascular necrosis",
                    "references": ["avascular necrosis", "SECRET_REF_2"],
                    "answer_type": "OPEN",
                }),
            ]) + "\n",
            encoding="utf-8",
        )

        self.train_ds = VQAMED2021Dataset(str(train_jsonl), "train", 2, True, True)
        self.test_ds = VQAMED2021Dataset(str(test_jsonl), "test", 1, True, True)
        self.train_batch = [self.train_ds[0], self.train_ds[1]]
        self.test_batch = [self.test_ds[0]]

    def tearDown(self) -> None:
        self._temp_dir.cleanup()

    def test_a0_and_a1_skip_biomedclip(self) -> None:
        for enable_adapter in (False, True):
            cfg = make_cfg(enable_visual_adapter=enable_adapter, requires_biomedclip=False)
            train_out = VQAMED2021TrainCollator(FakeProcessor("right"), cfg)(self.train_batch)
            self.assertNotIn("biomed_image_tensors", train_out)
            self.assertNotIn("biomed_text_tokens", train_out)

            eval_out, meta = VQAMED2021EvalCollator(FakeProcessor("left"), cfg)(self.test_batch)
            self.assertNotIn("biomed_image_tensors", eval_out)
            self.assertEqual(meta[0]["references"], ["avascular necrosis", "SECRET_REF_2"])

    def test_a3_builds_biomedclip_with_raw_question_only(self) -> None:
        cfg = make_cfg(enable_visual_adapter=True, requires_biomedclip=True)
        tok = FakeBioMedTokenizer()
        tfm = FakeBioMedTransform()
        train_out = VQAMED2021TrainCollator(FakeProcessor("right"), cfg, tfm, tok)(self.train_batch)
        self.assertEqual(tuple(train_out["biomed_image_tensors"].shape), (2, 3, 8, 8))
        self.assertEqual(tok.calls[0], ["is this image normal?", "what abnormality is seen?"])

        proc = FakeProcessor("left")
        eval_out, _ = VQAMED2021EvalCollator(proc, cfg, tfm, tok)(self.test_batch)
        self.assertIn("biomed_image_tensors", eval_out)
        self.assertNotIn("SECRET_REF_2", "\n".join(proc.call_records[-1]["texts"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)