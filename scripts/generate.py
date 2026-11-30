"""从 checkpoint 生成翻译。支持两种 checkpoint：

- 新流程（scripts/train.py）：WordLevel 词表，序列格式 `src <eos_de> tgt <eos_en>`
- 更早的 workdir：BPE 词表（需要 tokenizers），序列格式相同

每步只在 device 上 argmax，D2H 一个 token id。

用法：
    python scripts/generate.py --workdir /tmp/run --prompt "hallo welt"
    python scripts/generate.py --workdir ~/LLMSYS/result/workdir_iwslt10000_ffn1024_len96 \
        --prompt "ich habe hunger ." --max_new_tokens 40
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mytorch as mt
from mytorch import Device
from mytorch.nn import DecoderLM, greedy_generate

from train import ckpt_key

# 两代 config 的键名差异
META_ALIASES = {
    "vocab_size": ("n_vocab", "vocab_size"),
    "d_model": ("d_model", "n_embd"),
    "n_heads": ("n_head", "n_heads"),
    "n_layers": ("n_layers", "n_layer"),
    "max_len": ("max_len", "n_positions"),
    "d_ff": ("d_ff", "middle_dim"),
    "dropout": ("dropout", "p_dropout"),
}


def read_meta(workdir: str) -> dict:
    path = os.path.join(workdir, "train_config.json")
    raw = json.load(open(path)) if os.path.exists(path) else {}
    meta = {}
    for key, names in META_ALIASES.items():
        for name in names:
            if name in raw:
                meta[key] = raw[name]
                break
    # 老 config 没有 lowercase 字段：WordLevel 词表按小写建表，BPE 保持原样
    meta["lowercase"] = raw.get(
        "lowercase", str(raw.get("tokenizer", "")).lower() == "wordlevel"
    )
    return meta


class TokenizerHub:
    """统一 WordLevel（自研）与 BPE（tokenizers）两种词表。"""

    def __init__(self, workdir: str):
        path = os.path.join(workdir, "tokenizer.json")
        if not os.path.exists(path):
            raise SystemExit(f"缺少 {path}（先训练一次）")
        data = json.load(open(path))
        self.kind = data["model"]["type"]
        self._data = data
        self._fast = None
        if self.kind == "WordLevel":
            self.vocab = data["model"]["vocab"]
            self.inv = {i: t for t, i in self.vocab.items()}
            self.lowercase = True
        else:
            try:
                from tokenizers import Tokenizer
            except ImportError as exc:  # pragma: no cover
                raise SystemExit(
                    "该 checkpoint 使用 BPE 词表，需要 pip install tokenizers"
                ) from exc
            self._fast = Tokenizer.from_file(path)
            self.vocab = data["model"]["vocab"]
            self.lowercase = False

    def encode(self, text: str, lowercase: bool) -> list[int]:
        if lowercase:
            text = text.lower()
        if self._fast is not None:
            return self._fast.encode(text).ids
        return [self.vocab.get(t, self.vocab.get("<unk>", 0)) for t in text.split()]

    def decode(self, ids: list[int]) -> str:
        if self._fast is not None:
            return self._fast.decode(ids)
        specials = {"<pad>", "<unk>", "<eos_de>", "<eos_en>", "<sep>", "<eos>"}
        return " ".join(
            self.inv.get(i, "<unk>") for i in ids if self.inv.get(i) not in specials
        )

    def id(self, token: str):
        if self._fast is not None:
            return self._fast.token_to_id(token)
        return self.vocab.get(token)


def build_model(workdir: str, vocab_size: int, meta: dict):
    model = DecoderLM(
        vocab_size,
        int(meta.get("d_model", 128)),
        int(meta.get("n_heads", 4)),
        int(meta.get("n_layers", 4)),
        int(meta.get("max_len", 128)),
        d_ff=int(meta.get("d_ff", 0)) or None,
        dropout=0.0,
        device=Device.cpu(),
    )
    ckpt = os.path.join(workdir, "model_latest.npz")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(workdir, "model_best.npz")
    state = np.load(ckpt)
    weights = {
        name: mt.from_numpy(state[ckpt_key(name)])
        for name, _ in model.named_parameters()
    }
    model.load_state_dict(weights)
    return model.eval()


def build_prompt(tokens: TokenizerHub, text: str, lowercase: bool, max_len: int) -> list[int]:
    """截断时保留分隔符（从源语言一侧截尾），否则模型会立刻吐 EOS。"""
    body = tokens.encode(text, lowercase)
    eos_de = tokens.id("<eos_de>")
    sep = tokens.id("<sep>")
    if eos_de is not None:
        return body[: max_len - 1] + [eos_de]        # 旧流程：src <eos_de> tgt
    return [sep] + body[: max_len - 2] + [sep]       # 新流程：<sep> src <sep> tgt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="workdir")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=60)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()

    device = Device.cpu() if args.device == "cpu" else Device.cuda(0)
    meta = read_meta(args.workdir)
    tokens = TokenizerHub(args.workdir)
    # 模型词表以 checkpoint 的配置为准（BPE 可能没长到请求的 vocab_size）
    vocab_size = int(meta.get("vocab_size") or len(tokens.vocab))
    model = build_model(args.workdir, vocab_size, meta)
    if device != Device.cpu():
        model.to(device)

    ids = build_prompt(tokens, args.prompt, meta.get("lowercase", False), model.max_len)
    print(f"[prompt] {tokens.decode(ids)!r}")

    out = greedy_generate(
        model,
        mt.from_numpy(np.asarray([ids], dtype=np.float32), device=device),
        args.max_new_tokens,
        eos_id=tokens.id("<eos_en>"),
    )
    print(f"[gen] {tokens.decode(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())