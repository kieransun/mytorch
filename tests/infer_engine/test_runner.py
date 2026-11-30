"""P0 验收①：paged 路径与"每 token 重算前缀"逐 token 一致。

这是整条路线的地基——不一致的话，后面所有性能数字都没有意义。
"""

import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.tensor import no_grad
from mytorch.nn import DecoderLM

infer_engine = pytest.importorskip(
    "mytorch.infer_engine", reason="infer_engine 重建中（Stage 0）"
)
InferEngine = infer_engine.InferEngine
PagedKVCache = infer_engine.PagedKVCache

GRAPH_TESTS = pytest.mark.skipif(
    not hasattr(InferEngine, "enable_graph"),
    reason="CUDA Graph 尚未重建",
)

CPU = Device.cpu()
DEVICES = [CPU]
try:
    from mytorch.ops.cuda.backend import cuda_available

    if cuda_available():
        DEVICES.append(Device.cuda(0))
except Exception:  # pragma: no cover
    pass

VOCAB, C, N_HEAD, N_LAYER, MAX_LEN, D_FF = 32, 32, 4, 2, 64, 64
BLOCK = 16
HEAD_DIM = C // N_HEAD


def _model(device):
    m = DecoderLM(
        VOCAB, C, N_HEAD, N_LAYER, MAX_LEN, d_ff=D_FF, dropout=0.0, device=device
    )
    m.eval()
    return m


def _cache(device, num_blocks=32, max_seqs=4):
    return PagedKVCache(
        num_blocks=num_blocks,
        block_size=BLOCK,
        n_layers=N_LAYER,
        n_kv_heads=N_HEAD,
        head_dim=HEAD_DIM,
        max_seqs=max_seqs,
        max_len=MAX_LEN,
        device=device,
    )


def _no_cache_greedy(model, prompt_host, steps, device):
    """参考路径：每生成一个 token 就把整条前缀重算一遍。"""
    host = prompt_host.astype(np.float32).copy()
    out = []
    with no_grad():
        for _ in range(steps):
            logits = model(from_numpy(host, device=device))
            nxt = int(logits[0, -1, :].argmax().item())
            out.append(nxt)
            host = np.concatenate(
                [host, np.array([[float(nxt)]], np.float32)], axis=1
            )
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_prefill_logits_match_dense(device):
    model = _model(device)
    prompt = np.array([[3, 7, 11, 5, 2]], np.float32)
    engine = InferEngine(model, _cache(device))
    engine.add_request(0, from_numpy(prompt, device=device))

    with no_grad():
        want = model(from_numpy(prompt, device=device))[0, -1, :].to_numpy()
    np.testing.assert_allclose(
        engine.logits(0).to_numpy(), want, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("steps", [1, 8, 16])
def test_greedy_matches_no_cache(device, steps):
    model = _model(device)
    prompt = np.array([[3, 7, 11, 5, 2]], np.float32)
    want = _no_cache_greedy(model, prompt, steps, device)

    engine = InferEngine(model, _cache(device))
    engine.add_request(0, from_numpy(prompt, device=device))
    got = [engine.step()[0] for _ in range(steps)]

    assert got == want


@pytest.mark.parametrize("device", DEVICES)
def test_ragged_batch_matches_individual_runs(device):
    """两条长度不同的序列同批 decode，各自结果与单独跑一致。"""
    model = _model(device)
    prompts = {
        0: np.array([[3, 7, 11, 5, 2]], np.float32),
        1: np.array([[9, 1, 4, 6, 8, 2, 3, 5, 7]], np.float32),
    }
    steps = 6
    want = {sid: _no_cache_greedy(model, p, steps, device) for sid, p in prompts.items()}

    engine = InferEngine(model, _cache(device))
    for sid, p in prompts.items():
        engine.add_request(sid, from_numpy(p, device=device))

    got = {sid: [] for sid in prompts}
    for _ in range(steps):
        for sid, tok in engine.step().items():
            got[sid].append(tok)

    for sid in prompts:
        assert got[sid] == want[sid], f"sequence {sid} diverged"


@pytest.mark.parametrize("device", DEVICES)
def test_lengths_and_blocks_tracked(device):
    model = _model(device)
    ids = [(i % VOCAB) for i in range(1, 41)]
    prompt = np.array([ids], np.float32)  # T=40 → 3 块
    cache = _cache(device)
    engine = InferEngine(model, cache)
    engine.add_request(0, from_numpy(prompt, device=device))

    assert cache.seq_len(0) == 40
    assert cache.allocator.used_blocks == 3

    engine.step()
    assert cache.seq_len(0) == 41
    assert cache.allocator.used_blocks == 3  # 41 仍在第 3 块内

    engine.step()
    assert cache.seq_len(0) == 42
    engine.finish(0)
    assert cache.allocator.used_blocks == 0
    assert engine.active() == []


CUDA_ONLY = [d for d in DEVICES if d.is_cuda]


@pytest.mark.skipif(not CUDA_ONLY, reason="需要 CUDA 才能统计分配次数")
def test_alloc_calls_per_token_stays_small():
    """P1 的核心指标：arena 之后每 token 不再有 per-op 动态分配。"""
    from mytorch.storage.cuda_allocator import get_cuda_allocator

    device = CUDA_ONLY[0]
    model = _model(device)
    cache = _cache(device)
    engine = InferEngine(model, cache)
    prompt = np.array([[3, 7, 11, 5, 2]], np.float32)
    engine.add_request(0, from_numpy(prompt, device=device))

    alloc = get_cuda_allocator(device)
    for _ in range(3):
        engine.step()
    before = alloc.stats()["alloc_calls"]
    steps = 10
    for _ in range(steps):
        engine.step()
    per_token = (alloc.stats()["alloc_calls"] - before) / steps
    assert per_token <= 8, f"{per_token:.1f} allocs/token"


@pytest.mark.skipif(not CUDA_ONLY, reason="CUDA Graph 需要 CUDA 后端")
@GRAPH_TESTS
def test_graph_replay_matches_eager():
    """捕获后的重放必须与 eager 路径逐 token 一致。"""
    device = CUDA_ONLY[0]
    model = _model(device)
    prompt = np.array([[3, 7, 11, 5, 2]], np.float32)
    steps = 16

    eager = InferEngine(model, _cache(device))
    eager.add_request(0, from_numpy(prompt, device=device))

    graphed = InferEngine(model, _cache(device))
    graphed.enable_graph(batch_sizes=[1])
    assert graphed.graph_enabled
    graphed.add_request(0, from_numpy(prompt, device=device))

    want = [eager.step()[0] for _ in range(steps)]
    got = [graphed.step()[0] for _ in range(steps)]
    assert got == want

    eager.close()
    graphed.close()


@pytest.mark.skipif(not CUDA_ONLY, reason="CUDA Graph 需要 CUDA 后端")
@GRAPH_TESTS
def test_graph_matches_eager_ragged():
    device = CUDA_ONLY[0]
    model = _model(device)
    prompts = {
        0: np.array([[3, 7, 11, 5, 2]], np.float32),
        1: np.array([[9, 1, 4, 6, 8, 2, 3, 5, 7]], np.float32),
    }
    steps = 10

    eager = InferEngine(model, _cache(device))
    graphed = InferEngine(model, _cache(device))
    graphed.enable_graph(batch_sizes=[2])
    for sid, p in prompts.items():
        eager.add_request(sid, from_numpy(p, device=device))
        graphed.add_request(sid, from_numpy(p, device=device))

    want = {sid: [] for sid in prompts}
    got = {sid: [] for sid in prompts}
    for _ in range(steps):
        for sid, tok in eager.step().items():
            want[sid].append(tok)
        for sid, tok in graphed.step().items():
            got[sid].append(tok)
    assert got == want

    eager.close()
    graphed.close()


def test_unknown_sequence_is_rejected():
    model = _model(CPU)
    engine = InferEngine(model, _cache(CPU))
    with pytest.raises(KeyError):
        engine.logits(99)


@pytest.mark.parametrize("field", ["n_kv_heads", "head_dim", "n_layers", "max_len"])
def test_rejects_cache_model_mismatch(field):
    model = _model(CPU)
    kwargs = dict(
        num_blocks=32, block_size=BLOCK, n_layers=N_LAYER, n_kv_heads=N_HEAD,
        head_dim=HEAD_DIM, max_seqs=4, max_len=MAX_LEN, device=CPU,
    )
    if field == "n_kv_heads":
        kwargs["n_kv_heads"] = N_HEAD // 2
    elif field == "head_dim":
        kwargs["head_dim"] = HEAD_DIM // 2
    elif field == "n_layers":
        kwargs["n_layers"] = N_LAYER + 1
    else:
        kwargs["max_len"] = MAX_LEN + 1
    with pytest.raises(ValueError):
        InferEngine(model, PagedKVCache(**kwargs))


def test_rejects_unknown_matmul_impl():
    with pytest.raises(ValueError):
        InferEngine(_model(CPU), _cache(CPU), matmul_impl="nope")


def test_rejects_prompt_longer_than_model_max_len():
    model = _model(CPU)
    engine = InferEngine(model, _cache(CPU))
    too_long = np.zeros((1, MAX_LEN + 1), np.float32)
    with pytest.raises(ValueError):
        engine.add_request(0, from_numpy(too_long))
    assert engine.active() == []
    assert engine.cache.live_seqs() == []


@pytest.mark.skipif(not CUDA_ONLY, reason="需要 CUDA 才能构造跨设备模型")
def test_rejects_prompt_on_wrong_device():
    device = CUDA_ONLY[0]
    engine = InferEngine(_model(device), _cache(device))
    with pytest.raises(ValueError):
        engine.add_request(0, from_numpy(np.array([[3, 7]], np.float32)))


@pytest.mark.skipif(not CUDA_ONLY, reason="需要 CUDA 才能构造跨设备模型")
def test_rejects_cache_on_other_device():
    model = _model(CPU)
    with pytest.raises(ValueError):
        InferEngine(model, _cache(CUDA_ONLY[0]))


@pytest.mark.skipif(not CUDA_ONLY, reason="CUDA Graph 需要 CUDA 后端")
@GRAPH_TESTS
def test_graph_capture_with_cublas_without_prior_step():
    """cuBLAS 的 handle 必须在捕获前创建；enable_graph 自己负责 warmup。"""
    device = CUDA_ONLY[0]
    model = _model(device)
    prompt = np.array([[3, 7, 11, 5, 2]], np.float32)
    steps = 8

    eager = InferEngine(model, _cache(device), matmul_impl="auto")
    eager.add_request(0, from_numpy(prompt, device=device))

    graphed = InferEngine(model, _cache(device), matmul_impl="auto")
    graphed.enable_graph(batch_sizes=[1])   # 此前没有任何 step
    graphed.add_request(0, from_numpy(prompt, device=device))

    want = [eager.step()[0] for _ in range(steps)]
    got = [graphed.step()[0] for _ in range(steps)]
    assert got == want

    eager.close()
    graphed.close()
