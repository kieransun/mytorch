"""统一异常类型。"""


class MyTorchError(RuntimeError):
    """所有 MyTorch 运行时错误的基类。"""


class ShapeError(MyTorchError):
    """形状、步长或索引不合法。"""


class DeviceError(MyTorchError):
    """跨设备操作或设备不可用。"""


class OutOfMemoryError(MyTorchError):
    """显存分配失败。"""
