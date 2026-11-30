"""Matmul operand layout helpers (G2).

An operand is usable by cuBLAS without a copy iff, for its last two dims
(r, c), it is either dense row-major or its exact transpose (dense
column-major), and (for 3D) the batch stride is the packed r*c.

dense_matmul_kind returns 0 for row-major, 1 for column-major, and
None for anything else (caller must fall back to .contiguous()).
"""

from __future__ import annotations

from ..core.shape import is_contiguous


def dense_matmul_kind(shape, strides) -> int | None:
    if len(shape) not in (2, 3):
        return None
    if len(shape) != len(strides):
        return None
    if any(int(s) <= 0 for s in strides):
        return None

    r, c = int(shape[-2]), int(shape[-1])

    # Row-major (size-1 dims use the same leniency as TensorImpl.is_contiguous).
    if is_contiguous(shape, strides):
        return 0

    # Exact transpose of a dense row-major (r, c) buffer: physical (c, r).
    if int(strides[-2]) == 1 and int(strides[-1]) == r:
        if len(shape) == 3 and int(shape[0]) != 1 and int(strides[0]) != r * c:
            return None
        return 1

    return None


def prepare_matmul_operand(t):
    """Return t as a dense row/column-major view, or a contiguous copy."""
    if dense_matmul_kind(t.shape, t._impl.strides) is None:
        return t.contiguous()
    return t
