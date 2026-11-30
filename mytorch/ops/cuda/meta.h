#pragma once

#include <cstdint>

// 最多 8 维；当前模型 <= 4。超过时 Python 侧报错。
constexpr int MT_MAX_DIMS = 8;

struct TensorMeta {
  int32_t ndim;
  int32_t shape[MT_MAX_DIMS];
  int32_t strides[MT_MAX_DIMS];
};
