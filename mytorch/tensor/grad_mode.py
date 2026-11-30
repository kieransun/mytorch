"""全局 grad 模式。当前为单线程实现；多线程需改用 contextvars。"""

from __future__ import annotations

from contextlib import contextmanager

_enabled = True


def is_enabled() -> bool:
    return _enabled


@contextmanager
def no_grad():
    global _enabled
    previous = _enabled
    _enabled = False
    try:
        yield
    finally:
        _enabled = previous


@contextmanager
def enable_grad():
    global _enabled
    previous = _enabled
    _enabled = True
    try:
        yield
    finally:
        _enabled = previous


__all__ = ["is_enabled", "no_grad", "enable_grad"]
