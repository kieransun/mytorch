"""本地 CPU (vllm-cpu) 推理验证：mytorch checkpoint -> HF GPT2 -> vLLM。

与远端 GPU 流程完全同构（engine 参数 / 采样参数 / stop token 语义），
仅把模型目录指向本地转换产物，用于不上 GPU 的端到端验证。

序列长度从 HF config.json 的 n_positions 读取（wpe 表只有 n_positions 行），
不再硬编码——训练改过 model_max_length 后这里会自动跟随。

用法:
    .venv-vllm-cpu/bin/python project/infer_vllm_cpu.py \
        [--model DIR] [--prompt TEXT] [--expected TEXT]
"""

import argparse
import json
import os
import sys

# CPU 后端内存预算（必须在 import vllm 之前设置）：
# - KVCACHE_SPACE: KV cache 预留 GB 数，64 token 序列 1GB 绰绰有余（默认 4GB）
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")


def main(model_dir: str, prompt: str, expected: str | None) -> bool:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    n_pos = int(json.load(open(os.path.join(model_dir, "config.json")))["n_positions"])

    tok = AutoTokenizer.from_pretrained(model_dir)
    llm = LLM(
        model=model_dir,
        max_model_len=n_pos,     # 必须等于训练时的 n_positions（wpe 只有这么多行）
        enforce_eager=True,      # 小模型，编译/CUDA-graph 开销大于收益
        # CPU 后端此参数实际控制主机内存预留比例（尽管名字叫 gpu-memory）；
        # 默认 0.92 会因主机空闲内存不足而直接启动失败
        gpu_memory_utilization=0.25,
        # 权重是 fp32 且 config.json 未写 torch_dtype，vLLM 默认回落 bfloat16；
        # 显式钉 fp32，与转换产物/mytorch 语义严格一致
        dtype="float32",
    )

    prompt_ids = tok(prompt)["input_ids"]
    sp = SamplingParams(
        temperature=0,                              # 贪心解码，对齐 mytorch argmax
        max_tokens=max(1, n_pos - len(prompt_ids)), # 不能超过 wpe 行数
        stop_token_ids=[tok.vocab["<eos_en>"]],     # 目标语言句末符；不能用 <eos_de>
    )

    out = llm.generate([prompt], sp)[0]
    o = out.outputs[0]
    gen_text = o.text
    print(f"n_positions={n_pos}")
    print(f"PROMPT ({len(prompt_ids)} tokens): {prompt!r}")
    print(f"GEN    ({len(o.token_ids)} tokens, finish={o.finish_reason}): {gen_text!r}")

    if expected is None:
        print("未提供 --expected，仅打印结果（不判定）")
        return True

    ok = gen_text.strip() == expected.strip()
    print(f"vs expected: {'PASS' if ok else 'FAIL'}"
          + ("" if ok else f"\n  expected: {expected!r}"))
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hf_export")
    ap.add_argument("--prompt",
                    default="und natürlich teilen wir alle dieselben "
                            "anpassungsnotwendigkeiten .<eos_de>")
    ap.add_argument("--expected", default=None,
                    help="期望的贪心解码结果（由 convert_to_hf_gpt2.py 的 fp64 基线给出）；"
                         "不传则只打印")
    args = ap.parse_args()
    sys.exit(0 if main(args.model, args.prompt, args.expected) else 1)
