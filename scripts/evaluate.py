"""在验证/测试集上算 BLEU。

用法：
    python scripts/evaluate.py --workdir ~/LLMSYS/result/workdir_iwslt10000_ffn1024_len96 \
        --data_dir data/de-en_extracted/de-en --split test --limit 200
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mytorch as mt
from mytorch import Device
from mytorch.nn import greedy_generate

from generate import TokenizerHub, build_model, build_prompt, read_meta


def load_split(data_dir: str, split: str, limit: int):
    src = [l.strip() for l in open(os.path.join(data_dir, f"{split}.de"), encoding="utf-8")]
    tgt = [l.strip() for l in open(os.path.join(data_dir, f"{split}.en"), encoding="utf-8")]
    if limit:
        src, tgt = src[:limit], tgt[:limit]
    return src, tgt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="workdir")
    ap.add_argument("--data_dir", default="data/de-en_extracted/de-en")
    ap.add_argument("--split", default="test", choices=("valid", "test"))
    ap.add_argument("--limit", type=int, default=200, help="0 表示全量")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()

    device = Device.cpu() if args.device == "cpu" else Device.cuda(0)
    meta = read_meta(args.workdir)
    tokens = TokenizerHub(args.workdir)
    vocab_size = int(meta.get("vocab_size") or len(tokens.vocab))
    model = build_model(args.workdir, vocab_size, meta)
    if device != Device.cpu():
        model.to(device)

    src, ref = load_split(args.data_dir, args.split, args.limit)
    print(f"[data] {args.split}: {len(src)} 句 | model={model} | device={device}")

    hyps = []
    t0 = time.perf_counter()
    for i, text in enumerate(src):
        ids = build_prompt(tokens, text, meta.get("lowercase", False), model.max_len)
        out = greedy_generate(
            model,
            mt.from_numpy(np.asarray([ids], dtype=np.float32), device=device),
            args.max_new_tokens,
            eos_id=tokens.id("<eos_en>"),
        )
        hyps.append(tokens.decode(out).strip())
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(src)} | {time.perf_counter() - t0:.1f}s", flush=True)

    try:
        import sacrebleu
    except ImportError:
        raise SystemExit("需要 sacrebleu：pip install sacrebleu")

    for name in ("13a", "none"):
        bleu = sacrebleu.corpus_bleu(hyps, [ref], tokenize=name)
        print(f"[BLEU/{name}] {bleu.score:.2f}")

    for i in range(min(3, len(hyps))):
        print(f"\n[de ] {src[i][:70]}")
        print(f"[ref] {ref[i][:70]}")
        print(f"[hyp] {hyps[i][:70]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())