"""把 mytorch checkpoint (model_latest.npz) 转成 HF GPT2 格式，供 vLLM/transformers 使用。

架构等价性（转换前逐项核对过 mytorch 源码）:
  - DecoderLM: 预 LN block `x + MHA(ln_1(x)); x + FF(ln_2(x))` = GPT2Block ✓
  - GELU 为 tanh 近似式 = HF 的 gelu_new ✓
  - attention 缩放 1/sqrt(d_head) + 因果掩码 ✓
  - 独立学习的位置嵌入（wpe）✓；lm_head 与 wte 不共享（tie_word_embeddings=False）✓
  - LayerNorm1d = (x-mean)/sqrt(var+eps)*w+b，与 HF nn.LayerNorm 一致 ✓
  - 唯一结构性差异: mytorch 的 q/k/v 是三个独立 Linear，GPT2 是打包的 c_attn
    -> c_attn.weight = concat([q, k, v], axis=1)（两者都是 (in, out) 布局，无需转置）

用法:
    python project/convert_to_hf_gpt2.py \
        --workdir /path/to/workdir --out /path/to/hf_gpt2_out [--no-verify]
产出 HF 目录（config/model.safetensors/tokenizer），vLLM 直接 --model 指向它。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def convert(workdir: str, out_dir: str, ckpt: str = "model_latest.npz") -> dict:
    z = np.load(os.path.join(workdir, ckpt))
    state = {}

    # 记录实际被消费的 npz 键；转换结束时断言"一个都不能剩"。
    # 这是唯一能兜住静默丢参数的机制：此前 lm_head.bias（absmax 4.63）
    # 就是被无声丢弃的，而 verify() 的 fp64 复算恰好复刻了同样的遗漏，
    # 所以数值对账一路 PASS，却没发现转换出来的模型语义已经变了。
    used = set()

    def take(key):
        used.add(key)
        return z[key]

    state["transformer.wte.weight"] = take("token_embeddings.weights")
    state["transformer.wpe.weight"] = take("position_embeddings.weights")
    state["transformer.ln_f.weight"] = take("ln.weights")
    state["transformer.ln_f.bias"] = take("ln.bias")

    n_layer = len({k.split(".")[0] for k in z.files if k.startswith("t_layer_")})
    for i in range(n_layer):
        p = f"t_layer_{i + 1}."
        h = f"transformer.h.{i}."
        state[h + "ln_1.weight"] = take(p + "ln_1.weights")
        state[h + "ln_1.bias"] = take(p + "ln_1.bias")
        state[h + "ln_2.weight"] = take(p + "ln_2.weights")
        state[h + "ln_2.bias"] = take(p + "ln_2.bias")
        # q/k/v 打包成 GPT2 的 c_attn（(in, out) 布局，沿 out 轴 concat）
        qw, kw, vw = (take(p + f"attention.{x}_projection.weights") for x in "qkv")
        qb, kb, vb = (take(p + f"attention.{x}_projection.bias") for x in "qkv")
        state[h + "attn.c_attn.weight"] = np.concatenate([qw, kw, vw], axis=1)
        state[h + "attn.c_attn.bias"] = np.concatenate([qb, kb, vb], axis=0)
        state[h + "attn.c_proj.weight"] = take(p + "attention.out_projection.weights")
        state[h + "attn.c_proj.bias"] = take(p + "attention.out_projection.bias")
        state[h + "mlp.c_fc.weight"] = take(p + "ff.linear_in.weights")
        state[h + "mlp.c_fc.bias"] = take(p + "ff.linear_in.bias")
        state[h + "mlp.c_proj.weight"] = take(p + "ff.linear_out.weights")
        state[h + "mlp.c_proj.bias"] = take(p + "ff.linear_out.bias")

    # lm_head: mytorch (in, out)=(256,V) -> HF nn.Linear (out, in)=(V,256)
    state["lm_head.weight"] = np.ascontiguousarray(take("lm_head.weights").T)

    unused = sorted(set(z.files) - used)
    if unused:
        raise RuntimeError(
            "以下 checkpoint 参数没有映射到 HF 结构，转换后的模型语义会不一致:\n"
            f"  {unused}\n"
            "提示: HF GPT-2 的 lm_head 无 bias，若 npz 里出现 lm_head.bias，"
            "请用 DecoderLM(lm_head bias=False) 重新训练。")

    n_vocab, n_embd = state["transformer.wte.weight"].shape
    n_pos = state["transformer.wpe.weight"].shape[0]

    # 优先读训练时落盘的 train_config.json，避免 n_head / ln_eps 被硬编码写错
    meta = {}
    meta_path = os.path.join(workdir, "train_config.json")
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))

    config = {
        "architectures": ["GPT2LMHeadModel"],
        "model_type": "gpt2",
        "vocab_size": int(n_vocab),
        "n_positions": int(n_pos),
        "n_embd": int(n_embd),
        "n_layer": n_layer,
        "n_head": int(meta.get("n_head", 8)),
        "n_inner": int(state["transformer.h.0.mlp.c_fc.weight"].shape[1]),
        "activation_function": "gelu_new",
        "layer_norm_epsilon": float(meta.get("ln_eps", 1e-5)),
        "tie_word_embeddings": False,
        # 推理确定性: 关掉所有 dropout（训练时 0.1 只在训练态生效）
        "resid_pdrop": 0.0,
        "embd_pdrop": 0.0,
        "attn_pdrop": 0.0,
        "bos_token_id": None,
        "eos_token_id": None,
    }

    os.makedirs(out_dir, exist_ok=True)
    json.dump(config, open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    import torch

    sd = {k: torch.from_numpy(v) for k, v in state.items()}
    try:
        from safetensors.torch import save_file

        save_file(sd, os.path.join(out_dir, "model.safetensors"))
    except ImportError:
        torch.save(sd, os.path.join(out_dir, "pytorch_model.bin"))

    # tokenizer: 直接复用 mytorch 训练出的 tokenizer.json（字节级 BPE，与 GPT2 同族）
    import shutil

    shutil.copy(os.path.join(workdir, "tokenizer.json"), out_dir)
    json.dump({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "model_max_length": int(n_pos),
        "eos_token": "<eos_en>",
        "pad_token": "<pad>",
        "bos_token": None,
        "unk_token": None,
    }, open(os.path.join(out_dir, "tokenizer_config.json"), "w"), indent=2)

    print(f"转换完成: {out_dir} (n_layer={n_layer}, n_vocab={n_vocab}, n_embd={n_embd}, "
          f"middle_dim={config['n_inner']})")
    return {"out_dir": out_dir, "n_vocab": int(n_vocab), "n_embd": int(n_embd),
            "n_layer": n_layer, "n_pos": int(n_pos),
            "n_head": config["n_head"], "eps": config["layer_norm_epsilon"]}


def verify(info: dict, workdir: str, ckpt: str = "model_latest.npz"):
    """fp64 逐层复算 mytorch 语义 vs HF，做转换正确性仲裁。

    为什么用 fp64 而不是 fp32: fp32 的误差量级（~1e-5 相对）会把"映射写错"
    和"数值噪声"混在一起，失去仲裁能力。fp64 双侧能对齐到 1e-11~1e-15，
    对不上就一定是映射错误。

    注意: 这里的 numpy 复算必须与 convert() 的映射保持同步——两侧共用同一份
    遗漏时（如都忘记 lm_head.bias），数值对账会一路 PASS，却测不出语义差异。
    """
    import torch
    from transformers import GPT2LMHeadModel

    out_dir = info["out_dir"]
    z = {k: v.astype(np.float64) for k, v in
         np.load(os.path.join(workdir, ckpt)).items()}
    H, E = info["n_head"], info["n_embd"]
    dh = E // H
    n_pos = info["n_pos"]
    eps = info["eps"]

    assert "lm_head.bias" not in z, (
        "checkpoint 含 lm_head.bias，但 HF GPT-2 的 lm_head 无 bias，"
        "无法无损转换。请用 bias=False 的 lm_head 重新训练。")

    hf64 = GPT2LMHeadModel.from_pretrained(out_dir).double().eval()
    with torch.no_grad():
        hf_out = hf64(torch.tensor([[100, 200, 300, 400, 500]]), output_hidden_states=True)
    hs = [h.numpy() for h in hf_out.hidden_states]

    def ln(x, w, b, eps=eps):
        mu = x.mean(-1, keepdims=True)
        v = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) / np.sqrt(v + eps) * w + b

    def gelu(x):
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

    def softmax(x):
        e = np.exp(x - x.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)

    x = (z["token_embeddings.weights"][[100, 200, 300, 400, 500]]
         + z["position_embeddings.weights"][:5])[None]
    ok = np.abs(x - hs[0]).max() == 0
    # HF hidden_states = [embed, b0, b1, b2, ln_f(b3)]——最后一项是 ln_f 后的，
    # 不含裸 b3 输出，故最后一层只在 ln_f 与 logits 处对账
    for i in range(info["n_layer"]):
        p = f"t_layer_{i + 1}."
        B, T, _ = x.shape
        h = ln(x, z[p + "ln_1.weights"], z[p + "ln_1.bias"])
        qkv = h @ np.concatenate([z[p + f"attention.{c}_projection.weights"] for c in "qkv"], 1) \
            + np.concatenate([z[p + f"attention.{c}_projection.bias"] for c in "qkv"])
        q, k, v = [qkv[..., j * E:(j + 1) * E].reshape(B, T, H, dh).transpose(0, 2, 1, 3)
                   for j in range(3)]
        att = softmax(q @ k.transpose(0, 1, 3, 2) / dh ** 0.5
                      + np.triu(np.ones((T, T)), 1) * -1e9)
        o = (att @ v).transpose(0, 2, 1, 3).reshape(B, T, E)
        x = x + o @ z[p + "attention.out_projection.weights"] + z[p + "attention.out_projection.bias"]
        h2 = ln(x, z[p + "ln_2.weights"], z[p + "ln_2.bias"])
        f = gelu(h2 @ z[p + "ff.linear_in.weights"] + z[p + "ff.linear_in.bias"]) \
            @ z[p + "ff.linear_out.weights"] + z[p + "ff.linear_out.bias"]
        x = x + f
        if i < info["n_layer"] - 1:
            d = float(np.abs(x - hs[i + 1]).max())
            print(f"block{i} vs HF fp64: {d:.2e}")
            ok = ok and d < 1e-6

    x = ln(x, z["ln.weights"], z["ln.bias"])
    d = float(np.abs(x - hs[info["n_layer"]]).max())
    print(f"ln_f(b_last) vs HF fp64: {d:.2e}")
    ok = ok and d < 1e-6
    logits = x @ z["lm_head.weights"]  # mytorch 语义 (…,256)@(256,V)
    d = float(np.abs(logits - hf_out[0][0].numpy()).max())
    print(f"logits  vs HF fp64: {d:.2e}")
    ok = ok and d < 1e-8

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(workdir, "tokenizer.json"))
    vocab = tok.get_vocab()
    ids = list(tok.encode(
        "und natürlich teilen wir alle dieselben anpassungsnotwendigkeiten .<eos_de>").ids)
    g = list(ids)
    while len(g) < n_pos:
        nid = int(hf64(torch.tensor([g]))[0][0, -1].argmax())
        if nid == vocab["<eos_en>"]:
            break
        g.append(nid)
    print(f"HF fp64 贪心: {tok.decode(g[len(ids):])!r}")
    print("VERIFY", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir',
                    default='workdir')
    ap.add_argument('--out', default='hf_export')
    ap.add_argument('--ckpt', default='model_best.npz',
                    help='要转换的 checkpoint 文件名（默认 model_best.npz，'
                         '新流程会额外保存验证损失最优的一份）')
    ap.add_argument('--no-verify', action='store_true')
    args = ap.parse_args()
    info = convert(args.workdir, args.out, ckpt=args.ckpt)
    if not args.no_verify:
        ok = verify(info, args.workdir, ckpt=args.ckpt)
        sys.exit(0 if ok else 1)
