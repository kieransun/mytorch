"""基准：逐算子延迟 + 小 GPT 单步开销。

用法：
    python scripts/bench.py                 # 默认 CPU
    python scripts/bench.py --device cuda   # 需要已构建扩展
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mytorch as mt
from mytorch import Device
from mytorch.autograd import Adam
from mytorch.nn import CrossEntropy, DecoderLM, LayerNorm, Linear, MultiHeadAttention


_SYNC = [None]


def _sync() -> None:
    if _SYNC[0] is not None:
        _SYNC[0]()


def bench(fn, warmup=2, repeat=10):
    for _ in range(warmup):
        fn()
    _sync()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        _sync()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples), min(samples)


def device_from_arg(name: str) -> Device:
    if name == "cpu":
        return Device.cpu()
    if name == "cuda":
        return Device.cuda(0)
    raise SystemExit(f"unknown device: {name}")


def counter_snapshot(device: Device):
    if not device.is_cuda:
        return None
    from mytorch.storage.cuda_allocator import get_cuda_allocator
    from mytorch.ops.cuda.backend import cuda_sync_count

    stats = get_cuda_allocator(device).stats()
    return {
        "alloc_calls": stats["alloc_calls"],
        "free_calls": stats["free_calls"],
        "syncs": cuda_sync_count(),
        "reserved_mib": stats.get("reserved_bytes", 0) / 2**20,
        "used_mib": stats.get("used_bytes", 0) / 2**20,
        "high_mib": stats.get("used_high_bytes", 0) / 2**20,
        "mode": stats.get("mode", "-"),
    }


def bench_ops(device: Device) -> None:
    rng = np.random.RandomState(0)
    print(f"\n== 逐算子（{device}）==")
    print(f"{'op':28s} {'median(ms)':>11s} {'min(ms)':>9s}")

    n = 1 << 20
    a_np = rng.randn(n).astype(np.float32)
    b_np = rng.randn(n).astype(np.float32)
    a = mt.from_numpy(a_np, device=device)
    b = mt.from_numpy(b_np, device=device)
    for name, fn in (
        ("relu (1M)", lambda: a.relu()),
        ("add (1M)", lambda: a + b),
        ("mul scalar (1M)", lambda: a * 2.0),
        ("sum (1M)", lambda: a.sum()),
        ("exp (1M)", lambda: a.exp()),
    ):
        med, best = bench(fn)
        print(f"{name:28s} {med:11.3f} {best:9.3f}")

    m = 512
    x = mt.from_numpy(rng.randn(m, m).astype(np.float32), device=device)
    w = mt.from_numpy(rng.randn(m, m).astype(np.float32), device=device)
    med, best = bench(lambda: x @ w, repeat=5)
    gflops = 2 * m**3 / (med / 1000) / 1e9
    print(f"{'matmul 512x512x512':28s} {med:11.3f} {best:9.3f}   ({gflops:.1f} GFLOP/s)")

    layer = Linear(128, 256, device=device)
    lx = mt.from_numpy(rng.randn(64, 128).astype(np.float32), device=device)
    med, _ = bench(lambda: layer(lx))
    print(f"{'linear 64x128x256':28s} {med:11.3f}")

    ln = LayerNorm(128, device=device)
    med, _ = bench(lambda: ln(lx))
    print(f"{'layernorm 64x128':28s} {med:11.3f}")

    attn = MultiHeadAttention(64, 4, dropout=0.0, device=device)
    attn.eval()
    ax = mt.from_numpy(rng.randn(4, 32, 64).astype(np.float32), device=device)
    med, _ = bench(lambda: attn(ax), repeat=5)
    print(f"{'attention B4 T32 C64':28s} {med:11.3f}")

    V = 4096
    logits = mt.from_numpy(rng.randn(256, V).astype(np.float32), device=device, requires_grad=True)
    targets = mt.from_numpy(rng.randint(0, V, (256,)).astype(np.float32), device=device)
    ce = CrossEntropy()
    med, _ = bench(lambda: ce(logits, targets), repeat=5)
    print(f"{'cross_entropy 256x4096':28s} {med:11.3f}")


def bench_model(device: Device) -> None:
    V, C, H, L, T, B = 1024, 64, 4, 2, 32, 4
    model = DecoderLM(V, C, H, L, T, d_ff=256, dropout=0.1, device=device)
    model.train()
    opt = Adam(model.parameters(), lr=1e-3)
    ce = CrossEntropy()
    rng = np.random.RandomState(1)
    ids = mt.from_numpy(rng.randint(0, V, (B, T)).astype(np.float32), device=device)
    tgt = mt.from_numpy(rng.randint(0, V, (B * T,)).astype(np.float32), device=device)

    def step():
        model.zero_grad()
        loss = ce(model(ids).reshape(B * T, V), tgt)
        loss.backward()
        opt.step()
        return loss

    params = sum(p.numel for p in model.parameters())
    print(f"\n== 小 GPT 单步（{device}）==")
    print(f"params={params} | V={V} C={C} H={H} L={L} T={T} B={B}")

    step()
    _sync()
    steps = 10
    before = counter_snapshot(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    _sync()
    elapsed = (time.perf_counter() - t0) / steps * 1000.0
    after = counter_snapshot(device)
    print(f"{'step':28s} {elapsed:11.3f}")

    if before and after:
        # 减去循环末尾那一次显式 sync
        syncs = after["syncs"] - before["syncs"] - 1
        print(
            f"alloc/step={(after['alloc_calls'] - before['alloc_calls']) / steps:.1f} "
            f"free/step={(after['free_calls'] - before['free_calls']) / steps:.1f} "
            f"sync/step={max(syncs, 0) / steps:.2f}"
        )
        print(
            f"pool: used={after['used_mib']:.2f} MiB "
            f"high={after['high_mib']:.2f} MiB "
            f"reserved={after['reserved_mib']:.2f} MiB mode={after['mode']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--only", default="all", choices=("all", "ops", "model"))
    args = parser.parse_args()

    device = device_from_arg(args.device)
    if device.is_cuda:
        from mytorch.ops.cuda.backend import cuda_available
        from mytorch.storage.cuda_runtime import _ext

        if not cuda_available():
            raise SystemExit("CUDA backend is not available (build it with make build)")
        _SYNC[0] = _ext().sync

    if args.only in ("all", "ops"):
        bench_ops(device)
    if args.only in ("all", "model"):
        bench_model(device)


if __name__ == "__main__":
    main()