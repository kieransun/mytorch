"""算子 ID。backend 用整数 ID 做轻量分发。"""

from enum import IntEnum


class OpId(IntEnum):
    # map
    ID = 1
    NEG = 2
    RELU = 3
    EXP = 4
    LOG = 5
    TANH = 6
    SIGMOID = 7
    INV = 8
    GELU = 9

    # zip
    ADD = 20
    MUL = 21
    POW = 22
    RELU_BACK = 23
    LOG_BACK = 24
    TANH_BACK = 25
    SIGMOID_BACK = 26
    INV_BACK = 27

    SUB = 30
    DIV = 31
    GELU_BACK = 32

    # 比较（非可微，不进 autograd 图）
    EQ = 28
    NE = 29

    # reduce
    SUM = 40


__all__ = ["OpId"]
