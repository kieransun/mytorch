"""Layout detectors for G4 copy kernels.

Both return a tuple of kernel arguments, or None when the view does not
match the exact pattern. Callers must fall back to map_strided.
"""

from __future__ import annotations


def head_copy_args(shape, strides):
    """Detect one of the four attention head-copy patterns.

    Returns (B, H, T, Dh, sb, sh, st, db, dh, dt) where source/destination
    strides are in (b, h, t, d) order and the last dim is contiguous.
    """
    if len(shape) != 4 or len(strides) != 4:
        return None
    if int(strides[3]) != 1 or any(int(s) <= 0 for s in strides):
        return None
    B = int(shape[0])
    if B <= 0:
        return None

    # Layout (B, H, T, Dh): source patterns for split fwd / merge bwd.
    H, T, Dh = int(shape[1]), int(shape[2]), int(shape[3])
    if H > 0 and T > 0 and Dh > 0:
        C = H * Dh
        p_split_fwd = (T * C, Dh, C, 1)
        p_merge_bwd = (H * T * Dh, Dh, C, 1)
        if strides == p_split_fwd or strides == p_merge_bwd:
            return (B, H, T, Dh, strides[0], strides[1], strides[2],
                    H * T * Dh, T * Dh, Dh)

    # Layout (B, T, H, Dh): source patterns for split bwd / merge fwd.
    T, H, Dh = int(shape[1]), int(shape[2]), int(shape[3])
    if H > 0 and T > 0 and Dh > 0:
        C = H * Dh
        p_split_bwd = (T * C, Dh, T * Dh, 1)
        p_merge_fwd = (H * T * Dh, Dh, T * Dh, 1)
        if strides == p_split_bwd or strides == p_merge_fwd:
            # source (b,h,t,d) = (s_b, s_h, s_t, 1)
            return (B, H, T, Dh, strides[0], strides[2], strides[1],
                    T * C, Dh, C)

    return None


def transpose3d_args(shape, strides):
    """Detect a dense 3D transpose view (O, R, C) with strides (R*C, 1, R)."""
    if len(shape) != 3 or len(strides) != 3:
        return None
    O, R, C = int(shape[0]), int(shape[1]), int(shape[2])
    if O <= 0 or R <= 0 or C <= 0:
        return None
    if tuple(int(s) for s in strides) != (R * C, 1, R):
        return None
    return (O, R, C, R * C, 1, R, R * C, C, 1)
