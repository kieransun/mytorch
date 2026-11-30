"""训练入口：IWSLT14 de-en 单流 prefix-LM。

| 环节 | 行为 |
|---|---|
| 语料 | 读 `<split>.<src>` / `<split>.<tgt>`，`html.unescape` 清洗，test 截到 100 条 |
| 分词 | ByteLevel BPE（`<eos_src>/<eos_tgt>/<pad>` = 0/1/2），`workdir/tokenizer.json` 存在则复用 |
| 过滤 | train/validation 按真实 token 数过滤（`len(src)+len(tgt) <= max_length`），test 不过滤 |
| 编码 | `(N, 2, L)` int32，ids 右 pad，mask 只标 target 段 |
| batching | 整轮打乱后取前 `samples_per_epoch` 条，定长切批（不按长度分桶） |
| loss | 逐 token CE，按 target 权重和归一化 |
| LR | 线性 warmup + cosine 到 `min_lr` |
| 裁剪 | 全局 L2 范数裁剪 |
| 评估 | **每 epoch** 一次：validation loss + 100 条 test 贪心生成 + BLEU |
| 产物 | `train_config.json` / `config.json` / `tokenizer.json` / `gen_epoch*.json` / `eval_results_epoch*.json` / `model_latest.npz` / `model_best.npz` |
| 续训 | 启动时若存在 `model_latest.npz` 则恢复权重（不含优化器动量） |

与老脚本仅有的两处实现差异（结果等价，且是 DESIGN 的硬要求）：
  1. 生成时用 device 端 argmax，只 D2H 一个 int（老脚本下载整块 logits）；
  2. 梯度范数在 device 端求平方和，只 D2H 一个标量（老脚本逐参数 to_numpy）。

用法（参数名与老脚本一致，可直接沿用旧命令行）：
    python scripts/train.py --data_zip data/de-en.zip --workdir runs/base \
        --model_max_length 96 --n_epochs 20 --batch_size 128 --learning_rate 1e-3 \
        --samples_per_epoch 20000 --n_vocab 10000 --n_embd 256 --n_head 8

扩展参数（老脚本没有）：`--device cpu|cuda`、`--tokenizer bpe|wordlevel`、
`--n_layers`、`--synthetic`、`--max_steps`、`--log_every`。
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import random
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mytorch as mt
from mytorch import Device
from mytorch.autograd import Adam
from mytorch.nn import CrossEntropy, DecoderLM, clip_grad_norm_
from mytorch.myxla import pad_examples

PAD = "<pad>"


def eos_tokens(src_lang: str, tgt_lang: str):
    return f"<eos_{src_lang}>", f"<eos_{tgt_lang}>"


# ---------------------------------------------------------------------------
# 语料
# ---------------------------------------------------------------------------
def _read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def load_local_parallel(data_path, src_lang="de", tgt_lang="en"):
    """从本地 zip / 目录读取平行文本语料（无网络依赖）。"""
    root = os.path.expanduser(data_path)
    if not os.path.exists(root):
        raise FileNotFoundError(f"--data_zip 指向的路径不存在: {root}")

    if os.path.isfile(root) and zipfile.is_zipfile(root):
        extract_dir = root[:-4] + "_extracted"
        if not os.path.isdir(extract_dir):
            with zipfile.ZipFile(root) as z:
                z.extractall(extract_dir)
            print(f"解压数据集: {root} -> {extract_dir}")
        root = extract_dir

    corpus_dir = None
    for dirpath, _, filenames in os.walk(root):
        if f"train.{src_lang}" in filenames and f"train.{tgt_lang}" in filenames:
            corpus_dir = dirpath
            break
    if corpus_dir is None:
        raise FileNotFoundError(
            f"{data_path} 下找不到 train.{src_lang} / train.{tgt_lang}; "
            "请确认语料文件名符合 <split>.<lang> 约定"
        )

    dataset, used = {}, {}
    for split in ("train", "validation", "test"):
        stems = ["valid", "validation"] if split == "validation" else [split]
        src_p = tgt_p = None
        for stem in stems:
            s = os.path.join(corpus_dir, f"{stem}.{src_lang}")
            t = os.path.join(corpus_dir, f"{stem}.{tgt_lang}")
            if os.path.exists(s) and os.path.exists(t):
                src_p, tgt_p = s, t
                used[split] = stem
                break
        if src_p is None:
            raise FileNotFoundError(
                f"{corpus_dir} 缺少 {split} 分割（尝试过 {stems} 的 "
                f".{src_lang}/.{tgt_lang}）"
            )

        src_lines, tgt_lines = _read_lines(src_p), _read_lines(tgt_p)
        if len(src_lines) != len(tgt_lines):
            raise ValueError(
                f"{split} 源/目标行数不一致: {len(src_lines)} vs {len(tgt_lines)} ({src_p})"
            )
        dataset[split] = [
            {src_lang: s, tgt_lang: t} for s, t in zip(src_lines, tgt_lines)
        ]

    print(
        f"本地语料: {corpus_dir} (文件前缀 {used}, 行数 "
        + ", ".join(f"{k}={len(v)}" for k, v in dataset.items())
        + ")"
    )
    return dataset, src_lang, tgt_lang


def get_dataset(
    dataset_name, model_max_length, src_lang="de", tgt_lang="en", data_zip=None
):
    """本地 data_zip 优先；否则走 HF Hub（nested / flat 两种布局都兼容）。"""
    if data_zip:
        dataset, src_key, tgt_key = load_local_parallel(data_zip, src_lang, tgt_lang)
        dataset = {
            split: [
                {
                    k: html.unescape(v) if isinstance(v, str) else v
                    for k, v in example.items()
                }
                for example in rows
            ]
            for split, rows in dataset.items()
        }
        dataset["test"] = dataset["test"][:100]
        print(
            json.dumps(
                {
                    "data_size": {split: len(dataset[split]) for split in dataset},
                    "keys": [src_key, tgt_key],
                    "source": data_zip,
                },
                indent=4,
            )
        )
        return dataset, src_key, tgt_key

    try:
        import datasets
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "未安装 datasets，且没有给 --data_zip；"
            "离线环境请用 --data_zip data/de-en.zip"
        ) from exc

    raw = {}
    for split in ["train", "validation", "test"]:
        try:
            raw[split] = datasets.load_dataset(
                dataset_name, split=split, trust_remote_code=True
            )
        except Exception as exc:  # pragma: no cover
            raise RuntimeError(
                f'failed to load split="{split}" of "{dataset_name}": {exc}\n'
                "hint: 无外网的机器请改用 --data_zip 指向本地 de-en.zip"
            ) from exc

    first = raw["train"][0]
    pick = (lambda ex: ex["translation"]) if "translation" in first else (lambda ex: ex)

    sample = pick(first)
    src_key, tgt_key = src_lang, tgt_lang
    missing = [k for k in (src_key, tgt_key) if k not in sample]
    if missing:
        raise KeyError(
            f'language key(s) {missing} not found in dataset "{dataset_name}". '
            f"available keys: {sorted(sample.keys())}."
        )

    # 语料里带 HTML 实体（如 "we &apos;re"），不清洗会污染 BPE 与 BLEU
    dataset = {
        split: [
            {k: html.unescape(v) if isinstance(v, str) else v for k, v in pick(ex).items()}
            for ex in raw[split]
        ]
        for split in raw
    }
    dataset["test"] = dataset["test"][:100]
    print(
        json.dumps(
            {"data_size": {s: len(dataset[s]) for s in dataset}, "keys": [src_key, tgt_key]},
            indent=4,
        )
    )
    return dataset, src_key, tgt_key


# ---------------------------------------------------------------------------
# 分词
# ---------------------------------------------------------------------------
class WordLevel:
    """空格切分词表（零依赖；仅 --tokenizer wordlevel 或 --synthetic 用）。"""

    kind = "WordLevel"

    def __init__(self, vocab, lowercase=True):
        self.vocab = vocab
        self.lowercase = lowercase

    def encode_ids(self, text):
        if self.lowercase:
            text = text.lower()
        return [self.vocab.get(t, self.vocab.get("<unk>", 0)) for t in text.split()]

    def with_eos(self, text, eos):
        return self.encode_ids(text) + [self.vocab[eos]]

    def id(self, token):
        return self.vocab.get(token)

    def decode(self, ids):
        specials = set(self.vocab) & {
            "<pad>", "<unk>", "<eos_de>", "<eos_en>", "<eos_src>", "<eos_tgt>"
        }
        inv = {i: t for t, i in self.vocab.items()}
        return " ".join(inv.get(i, "<unk>") for i in ids if inv.get(i) not in specials)

    def save(self, path):
        json.dump(
            {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [],
                "normalizer": None,
                "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": None,
                "decoder": None,
                "model": {"type": "WordLevel", "vocab": self.vocab, "unk_token": "<unk>"},
            },
            open(path, "w"),
            ensure_ascii=False,
        )


class BPE:
    """ByteLevel BPE，配置与早期 checkpoint 的 tokenizer.json 一致。"""

    kind = "BPE"

    def __init__(self, tok):
        self._tok = tok
        self.vocab = tok.get_vocab()
        self.lowercase = False

    def encode_ids(self, text):
        return self._tok.encode(text).ids

    def with_eos(self, text, eos):
        return self._tok.encode(f"{text}{eos}").ids

    def id(self, token):
        return self._tok.token_to_id(token)

    def decode(self, ids):
        return self._tok.decode(ids)

    def save(self, path):
        self._tok.save(path)


def train_bpe_tokenizer(pairs, vocab_size, src_lang, tgt_lang):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    eos_src, eos_tgt = eos_tokens(src_lang, tgt_lang)
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel(add_prefix_space=True, trim_offsets=True, use_regex=True)
    tok.post_processor = processors.ByteLevel(
        add_prefix_space=True, trim_offsets=False, use_regex=True
    )
    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        special_tokens=[eos_src, eos_tgt, PAD],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    # 与老脚本一致：按 [src, tgt] 两组文本喂给 BPE
    tok.train_from_iterator([[de, en] for de, en in pairs], trainer)
    return BPE(tok)


def train_wordlevel_tokenizer(pairs, vocab_size, src_lang, tgt_lang):
    eos_src, eos_tgt = eos_tokens(src_lang, tgt_lang)
    counts = {}
    for de, en in pairs:
        for token in (de + " " + en).lower().split():
            counts[token] = counts.get(token, 0) + 1
    words = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    vocab = {eos_src: 0, eos_tgt: 1, PAD: 2, "<unk>": 3}
    for word, _ in words:
        if len(vocab) >= vocab_size:
            break
        vocab.setdefault(word, len(vocab))
    return WordLevel(vocab)


def load_or_train_tokenizer(pairs, vocab_size, src_lang, tgt_lang, workdir, kind):
    """复用已存在的 tokenizer —— 词表顺序变了会让旧 checkpoint 的 embedding 静默错位。"""
    path = os.path.join(workdir, "tokenizer.json")
    if not os.path.exists(os.path.join(workdir, "config.json")):
        json.dump({"model_type": "gpt2"}, open(os.path.join(workdir, "config.json"), "w"))
    if os.path.exists(path):
        data = json.load(open(path))
        model_type = data["model"]["type"]
        if model_type == "BPE":
            from tokenizers import Tokenizer

            tok = BPE(Tokenizer.from_file(path))
        else:
            tok = WordLevel(data["model"]["vocab"])
        print(f"tokenizer 复用: {path} ({tok.kind}, vocab={len(tok.vocab)})")
        return tok

    if kind == "bpe":
        tok = train_bpe_tokenizer(pairs, vocab_size, src_lang, tgt_lang)
    else:
        tok = train_wordlevel_tokenizer(pairs, vocab_size, src_lang, tgt_lang)
    tok.save(path)
    json.dump({"model_type": "gpt2"}, open(os.path.join(workdir, "config.json"), "w"))
    print(f"tokenizer 训练完成: {path} ({tok.kind}, vocab={len(tok.vocab)})")
    return tok


def filter_by_tokens(dataset, tokenizer, src_key, tgt_key, max_length,
                     splits=("train", "validation")):
    """按真实 token 数过滤，保证每条样本都完整保留 <eos_src>/<eos_tgt>。"""
    eos_src, eos_tgt = eos_tokens(src_key, tgt_key)

    def fits(example):
        n_src = len(tokenizer.with_eos(example[src_key], eos_src))
        n_tgt = len(tokenizer.with_eos(example[tgt_key], eos_tgt))
        return n_src + n_tgt <= max_length

    out, dropped = {}, {}
    for split, rows in dataset.items():
        kept = [ex for ex in rows if fits(ex)] if split in splits else list(rows)
        dropped[split] = len(rows) - len(kept)
        out[split] = kept

    print(
        json.dumps(
            {
                "filter": f"token_length <= {max_length}",
                "kept": {k: len(v) for k, v in out.items()},
                "dropped": dropped,
                "keep_ratio": {
                    k: round(len(out[k]) / max(1, len(dataset[k])), 4) for k in dataset
                },
            },
            indent=4,
        )
    )
    return out


def preencode(examples, tokenizer, src_key, tgt_key, max_length):
    """(N, 2, L) int32：[:,0,:]=ids（右侧 pad），[:,1,:]=target mask。"""
    eos_src, eos_tgt = eos_tokens(src_key, tgt_key)
    pad_id = tokenizer.id(PAD)
    arr = np.zeros((len(examples), 2, max_length), dtype=np.int32)
    arr[:, 0, :] = pad_id
    for i, example in enumerate(examples):
        src_ids = tokenizer.with_eos(example[src_key], eos_src)
        tgt_ids = tokenizer.with_eos(example[tgt_key], eos_tgt)
        n_src, end = len(src_ids), len(src_ids) + len(tgt_ids)
        assert end <= max_length, f"样本未被过滤: {end} > {max_length}"
        arr[i, 0, :end] = src_ids + tgt_ids
        arr[i, 1, n_src:end] = 1
    return arr


def collate_batch(examples, device, target_batch_size=None):
    """input_ids = ids[:, :-1]；labels = ids[:, 1:]；weights 只覆盖 target。

    传入 target_batch_size 时，在 host 阶段把最后一个 batch 补到固定 B；
    pad 行 ids 用 0、mask 保持 0，因此 weights=0，不参与 loss/grad。
    """
    if target_batch_size is not None:
        examples = pad_examples(examples, target_batch_size, pad_id=0)
    token_ids = examples[:, 0, :]
    tgt_mask = examples[:, 1, :]
    inputs = mt.from_numpy(token_ids[:, :-1].astype(np.float32), device=device)
    labels = mt.from_numpy(token_ids[:, 1:].reshape(-1).astype(np.float32), device=device)
    weights = mt.from_numpy(
        tgt_mask[:, 1:].reshape(-1).astype(np.float32), device=device
    )
    return inputs, labels, weights


# ---------------------------------------------------------------------------
# 学习率 / 优化
# ---------------------------------------------------------------------------
class LRSchedule:
    """线性 warmup + cosine 衰减（与老脚本同一公式）。"""

    def __init__(self, base_lr, min_lr, total_steps, warmup_steps):
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(0, min(warmup_steps, total_steps))
        self.step = 0

    def next(self):
        s = self.step
        self.step += 1
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.base_lr * (s + 1) / self.warmup_steps
        prog = (s - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        prog = min(1.0, max(0.0, prog))
        return self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
            1.0 + math.cos(math.pi * prog)
        )


# ---------------------------------------------------------------------------
# checkpoint（键名 = convert_to_hf 约定）
# ---------------------------------------------------------------------------
KEY_MAP = {
    "wte.weight": "token_embeddings.weights",
    "wpe.weight": "position_embeddings.weights",
    "ln_f.weight": "ln.weights",
    "ln_f.bias": "ln.bias",
    "lm_head.weight": "lm_head.weights",
}

LAYER_MAP = {
    "ln_1.weight": "ln_1.weights",
    "ln_1.bias": "ln_1.bias",
    "ln_2.weight": "ln_2.weights",
    "ln_2.bias": "ln_2.bias",
    "attn.q_proj.weight": "attention.q_projection.weights",
    "attn.q_proj.bias": "attention.q_projection.bias",
    "attn.k_proj.weight": "attention.k_projection.weights",
    "attn.k_proj.bias": "attention.k_projection.bias",
    "attn.v_proj.weight": "attention.v_projection.weights",
    "attn.v_proj.bias": "attention.v_projection.bias",
    "attn.out_proj.weight": "attention.out_projection.weights",
    "attn.out_proj.bias": "attention.out_projection.bias",
    "ffn.fc_in.weight": "ff.linear_in.weights",
    "ffn.fc_in.bias": "ff.linear_in.bias",
    "ffn.fc_out.weight": "ff.linear_out.weights",
    "ffn.fc_out.bias": "ff.linear_out.bias",
}


def ckpt_key(name):
    if name in KEY_MAP:
        return KEY_MAP[name]
    parts = name.split(".")
    if parts[0] == "blocks":
        layer = f"t_layer_{int(parts[1]) + 1}."
        rest = ".".join(parts[2:])
        if rest not in LAYER_MAP:
            raise KeyError(f"unmapped parameter: {name}")
        return layer + LAYER_MAP[rest]
    raise KeyError(f"unmapped parameter: {name}")


def save_checkpoint(model, path):
    arrays = {ckpt_key(name): p.to("cpu").to_numpy() for name, p in model.named_parameters()}
    np.savez(path, **arrays)
    print(f"Checkpoint saved: {path} ({len(arrays)} tensors)")


def load_checkpoint(model, path):
    """恢复权重；结构与形状必须完全一致（Adam 动量不落盘）。"""
    state = {}
    with np.load(path) as data:
        expected = {ckpt_key(name) for name, _ in model.named_parameters()}
        unexpected = set(data.files) - expected
        if unexpected:
            raise KeyError(
                f"checkpoint {path} 含模型没有的参数: {sorted(unexpected)}；"
                "通常是结构变了，请换新 workdir 重新训练"
            )
        for name, param in model.named_parameters():
            key = ckpt_key(name)
            if key not in data.files:
                raise KeyError(f"checkpoint {path} missing parameter: {key}")
            arr = data[key]
            if tuple(arr.shape) != tuple(param.shape):
                raise ValueError(
                    f"shape mismatch for {name}: checkpoint {arr.shape} vs model "
                    f"{tuple(param.shape)}"
                )
            state[name] = mt.from_numpy(arr)
    # load_state_dict 会按 param.device 搬运（CPU / cuda 都可用）
    model.load_state_dict(state)
    print(f"Checkpoint loaded: {path}")


# ---------------------------------------------------------------------------
# 训练 / 评估 / 生成
# ---------------------------------------------------------------------------
def loss_fn(model, ce, batch):
    inputs, labels, weights = batch
    logits = model(inputs)
    loss = ce(logits.reshape(-1, model.vocab_size), labels, weights)
    return loss, weights


def train_epoch(model, optimizer, ce, encoded, n_samples, batch_size, device,
                desc, schedule=None, grad_clip=0.0, log_every=20, max_steps=0):
    model.train()
    total = len(encoded)
    n = total if n_samples <= 0 else min(n_samples, total)
    perm = np.random.permutation(total)
    examples = encoded[perm[:n]]

    steps = math.ceil(len(examples) / batch_size)
    global_step = 0
    for i in range(0, len(examples), batch_size):
        batch = collate_batch(
            examples[i : i + batch_size], device, target_batch_size=batch_size
        )
        if schedule is not None:
            optimizer.lr = schedule.next()

        t0 = time.time()
        model.zero_grad()
        loss, weights = loss_fn(model, ce, batch)
        loss.backward()
        gnorm = clip_grad_norm_(model.parameters(), grad_clip, eps=1e-12) if grad_clip > 0 else float("nan")
        optimizer.step()
        batch_time = max(time.time() - t0, 1e-9)

        global_step += 1

        if log_every and (global_step % log_every == 0 or global_step == steps):
            print(
                f"Training ({desc}) step {global_step}/{steps} "
                f"loss={float(loss.item()):.4f} lr={optimizer.lr:.2e} "
                f"gnorm={gnorm:.2f} tokens_per_sec={batch[0].numel / batch_time:.0f}"
            )
        if max_steps and global_step >= max_steps:
            break
    return float(loss.item()) if steps else float("nan")


def evaluate_loss(model, ce, encoded, batch_size, device, desc):
    model.eval()
    losses = []
    for i in range(0, len(encoded), batch_size):
        batch = collate_batch(encoded[i : i + batch_size], device)
        with mt.no_grad():
            loss, _ = loss_fn(model, ce, batch)
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else float("nan")


def generate_sents(model, examples, src_key, tgt_key, tokenizer, model_max_length,
                   device):
    """贪心解码：device 端 argmax，只 D2H 一个 token id。"""
    model.eval()
    eos_src, eos_tgt = eos_tokens(src_key, tgt_key)
    eos_tgt_id = tokenizer.id(eos_tgt)
    gen_sents = []
    for example in examples:
        token_ids = tokenizer.with_eos(example[src_key], eos_src)
        len_src = len(token_ids)
        while len(token_ids) <= model_max_length:
            with mt.no_grad():
                ids = mt.from_numpy(
                    np.asarray([token_ids], dtype=np.float32), device=device
                )
                gen_id = int(model(ids)[:, -1, :].argmax().item())
            if gen_id == eos_tgt_id:
                break
            token_ids.append(gen_id)
        gen_sents.append(tokenizer.decode(token_ids[len_src:]))
    return gen_sents


def evaluate_bleu(examples, gen_sents, tgt_key):
    try:
        from sacrebleu.metrics import BLEU
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("需要 sacrebleu：pip install sacrebleu") from exc
    return {
        "bleu": BLEU().corpus_score(
            hypotheses=gen_sents,
            references=[[example[tgt_key] for example in examples]],
        ).score
    }


def synthetic_pairs(n, seed=0):
    rng = np.random.RandomState(seed)
    words = [f"w{i}" for i in range(40)]
    return [
        (
            " ".join(rng.choice(words, rng.randint(3, 8))),
            " ".join(rng.choice(words, rng.randint(3, 8))),
        )
        for _ in range(n)
    ]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(
    dataset_name="bbaaaa/iwslt14-de-en-preprocess",
    data_zip=None,
    model_max_length=96,
    n_epochs=20,
    batch_size=128,
    learning_rate=1e-3,
    min_lr=None,
    warmup_ratio=0.05,
    grad_clip=1.0,
    samples_per_epoch=20000,
    val_samples=1000,
    n_vocab=10000,
    n_embd=256,
    n_head=8,
    middle_dim=None,
    seed=11111,
    workdir=None,
    src_lang="de",
    tgt_lang="en",
    device="cpu",
    tokenizer="bpe",
    n_layers=4,
    synthetic=False,
    max_steps=0,
    log_every=20,
):
    np.random.seed(seed)
    random.seed(seed)
    mt.nn.init.seed(seed)

    if workdir is None:
        workdir = (
            f"./workdir_vocab{n_vocab}_embd{n_embd}_ffn{middle_dim or 4 * n_embd}"
        )
    os.makedirs(workdir, exist_ok=True)

    if middle_dim is None:
        middle_dim = 4 * n_embd
    if min_lr is None:
        min_lr = learning_rate * 0.1

    dev = Device.cpu() if device == "cpu" else Device.cuda(0)
    if dev.is_cuda:
        from mytorch.ops.cuda.backend import cuda_available

        if not cuda_available():
            raise SystemExit("CUDA backend 不可用；先 make build")

    meta = {
        "n_vocab": n_vocab,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_positions": model_max_length,
        "n_layer": n_layers,
        "middle_dim": middle_dim,
        "p_dropout": 0.1,
        "ln_eps": 1e-5,
        "bias": True,
        "lm_head_bias": False,
        "learning_rate": learning_rate,
        "min_lr": min_lr,
        "warmup_ratio": warmup_ratio,
        "grad_clip": grad_clip,
        "batch_size": batch_size,
        "samples_per_epoch": samples_per_epoch,
        "n_epochs": n_epochs,
        "seed": seed,
        "dataset_name": dataset_name,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "tokenizer": "BPE" if tokenizer == "bpe" else "WordLevel",
    }
    json.dump(meta, open(os.path.join(workdir, "train_config.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))

    model = DecoderLM(
        n_vocab,
        n_embd,
        n_head,
        n_layers,
        model_max_length,
        d_ff=middle_dim,
        dropout=0.1,
        device=dev,
    )
    n_params = sum(p.numel for p in model.parameters())
    print(f"模型参数: {n_params:,} ({len(list(model.parameters()))} 个张量)")

    optimizer = Adam(model.parameters(), lr=learning_rate)
    ce = CrossEntropy()

    # 断点续训：恢复权重（Adam 动量不保留）
    checkpoint_path = os.path.join(workdir, "model_latest.npz")
    if os.path.exists(checkpoint_path):
        load_checkpoint(model, checkpoint_path)

    # ---- 数据 ----
    if synthetic:
        train_pairs = synthetic_pairs(samples_per_epoch, seed)
        val_pairs = synthetic_pairs(max(val_samples, 16), seed + 1)
        dataset = {
            "train": [{src_lang: a, tgt_lang: b} for a, b in train_pairs],
            "validation": [{src_lang: a, tgt_lang: b} for a, b in val_pairs],
            "test": [{src_lang: a, tgt_lang: b} for a, b in val_pairs[:100]],
        }
        src_key, tgt_key = src_lang, tgt_lang
        print(json.dumps({"data_size": {k: len(v) for k, v in dataset.items()}}, indent=4))
    else:
        dataset, src_key, tgt_key = get_dataset(
            dataset_name=dataset_name,
            model_max_length=model_max_length,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            data_zip=data_zip,
        )

    # tokenizer 必须先就绪：长度过滤按真实 token 数判断
    tokens = load_or_train_tokenizer(
        pairs=[(ex[src_key], ex[tgt_key]) for ex in dataset["train"]],
        vocab_size=n_vocab,
        src_lang=src_key,
        tgt_lang=tgt_key,
        workdir=workdir,
        kind=tokenizer,
    )
    if len(tokens.vocab) > model.vocab_size:
        raise SystemExit(
            f"tokenizer 词表 {len(tokens.vocab)} 大于模型 {model.vocab_size}；"
            "请让 --n_vocab 与复用的 tokenizer 一致"
        )

    dataset = filter_by_tokens(
        dataset,
        tokenizer=tokens,
        src_key=src_key,
        tgt_key=tgt_key,
        max_length=model_max_length,
    )

    encoded = {
        split: preencode(dataset[split], tokens, src_key, tgt_key, model_max_length)
        for split in ("train", "validation")
    }

    steps_per_epoch = math.ceil(
        min(samples_per_epoch, len(encoded["train"])) / batch_size
    )
    total_steps = max(1, steps_per_epoch * n_epochs)
    schedule = LRSchedule(
        base_lr=learning_rate,
        min_lr=min_lr,
        total_steps=total_steps,
        warmup_steps=int(total_steps * warmup_ratio),
    )
    print(f"总步数 {total_steps}（warmup {int(total_steps * warmup_ratio)} 步）")

    best_val = float("inf")
    for epoch_idx in range(n_epochs):
        desc = f"epoch {epoch_idx} / {n_epochs}"

        train_epoch(
            model=model,
            optimizer=optimizer,
            ce=ce,
            encoded=encoded["train"],
            n_samples=samples_per_epoch,
            batch_size=batch_size,
            device=dev,
            desc=desc,
            schedule=schedule,
            grad_clip=grad_clip,
            log_every=log_every,
            max_steps=max_steps,
        )

        val_rows = encoded["validation"]
        if val_samples > 0:
            val_rows = val_rows[:val_samples]
        validation_loss = evaluate_loss(
            model, ce, val_rows, batch_size, dev, desc
        )
        print(f"Epoch {epoch_idx}: Validation Loss = {validation_loss}")

        gen_sents = generate_sents(
            model=model,
            examples=dataset["test"],
            src_key=src_key,
            tgt_key=tgt_key,
            tokenizer=tokens,
            model_max_length=model_max_length,
            device=dev,
        )
        gen_examples = [
            {"example": example, "gen": gen}
            for example, gen in zip(dataset["test"], gen_sents)
        ]
        json.dump(
            gen_examples, open(f"{workdir}/gen_epoch{epoch_idx}.json", "w"), indent=4
        )

        eval_scores = evaluate_bleu(
            examples=dataset["test"], gen_sents=gen_sents, tgt_key=tgt_key
        )
        print(f"Epoch {epoch_idx}: {eval_scores}")
        json.dump(
            {"validation_loss": float(validation_loss), **eval_scores},
            open(f"{workdir}/eval_results_epoch{epoch_idx}.json", "w"),
        )

        save_checkpoint(model, os.path.join(workdir, "model_latest.npz"))
        if validation_loss < best_val:
            best_val = validation_loss
            save_checkpoint(model, os.path.join(workdir, "model_best.npz"))
            print(
                f"Epoch {epoch_idx}: 新的 best val loss = {best_val:.4f}，"
                "已保存 model_best.npz"
            )

        if max_steps:
            print(f"reached max_steps={max_steps}")
            break

    return 0


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description="IWSLT14 de-en prefix-LM 训练")
    # 与老脚本同名的参数
    ap.add_argument("--dataset_name", default="bbaaaa/iwslt14-de-en-preprocess")
    ap.add_argument("--data_zip", default=None)
    ap.add_argument("--model_max_length", type=int, default=96)
    ap.add_argument("--n_epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--learning_rate", type=float, default=1e-3)
    ap.add_argument("--min_lr", type=float, default=None)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--samples_per_epoch", type=int, default=20000)
    ap.add_argument("--val_samples", type=int, default=1000)
    ap.add_argument("--n_vocab", type=int, default=10000)
    ap.add_argument("--n_embd", type=int, default=256)
    ap.add_argument("--n_head", type=int, default=8)
    ap.add_argument("--middle_dim", type=int, default=None)
    ap.add_argument("--seed", type=int, default=11111)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--src_lang", default="de")
    ap.add_argument("--tgt_lang", default="en")
    # 扩展参数
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--tokenizer", default="bpe", choices=("bpe", "wordlevel"))
    ap.add_argument("--n_layers", type=int, default=4)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=20)
    return ap.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    raise SystemExit(main(**vars(args)))