"""训练入口的冒烟测试：脚本能跑通，且 checkpoint 键名与导出脚本一致。"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


import pytest


@pytest.mark.parametrize("tokenizer", ["bpe", "wordlevel"])
def test_synthetic_training_writes_convertible_checkpoint(tmp_path, tokenizer):
    workdir = tmp_path / f"run-{tokenizer}"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "train.py"),
        "--synthetic",
        "--tokenizer", tokenizer,
        "--workdir", str(workdir),
        "--samples_per_epoch", "32",
        "--val_samples", "8",
        "--max_steps", "4",
        "--n_embd", "16",
        "--n_head", "2",
        "--n_layers", "1",
        "--middle_dim", "32",
        "--log_every", "2",
    ]
    out = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr

    assert (workdir / "model_latest.npz").exists()
    assert (workdir / "model_best.npz").exists()
    assert (workdir / "train_config.json").exists()
    assert (workdir / "tokenizer.json").exists()

    state = np.load(workdir / "model_latest.npz")
    # 与 scripts/convert_to_hf.py 的约定：这些键一个都不能少
    for key in (
        "token_embeddings.weights",
        "position_embeddings.weights",
        "ln.weights",
        "ln.bias",
        "lm_head.weights",
        "t_layer_1.ln_1.weights",
        "t_layer_1.attention.q_projection.weights",
        "t_layer_1.attention.out_projection.bias",
        "t_layer_1.ff.linear_in.weights",
        "t_layer_1.ff.linear_out.bias",
    ):
        assert key in state, key

    import json

    meta = json.load(open(workdir / "train_config.json"))
    assert meta["n_head"] == 2
    assert meta["n_layer"] == 1
    expected = "BPE" if tokenizer == "bpe" else "WordLevel"
    assert meta["tokenizer"] == expected
    tok = json.load(open(workdir / "tokenizer.json"))
    assert tok["model"]["type"] == expected