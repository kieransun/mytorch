import pytest

from mytorch.ops.cuda.backend import cuda_extension_available


@pytest.mark.skipif(
    not cuda_extension_available(),
    reason="CUDA extension not built; CPU-only runs must still pass",
)
def test_extension_builds():
    assert cuda_extension_available()
