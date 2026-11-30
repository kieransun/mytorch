import numpy as np
import pytest

from mytorch import Device, from_numpy
from mytorch.nn import Linear, Module, ModuleList, Parameter, Sequential


class Block(Module):
    def __init__(self):
        super().__init__()
        self.fc = Linear(3, 3)

    def forward(self, x):
        return self.fc(x)


class Net(Module):
    def __init__(self):
        super().__init__()
        self.head = Linear(2, 3)
        self.blocks = ModuleList([Block(), Block()])
        self.tail = Sequential(Linear(3, 2))

    def forward(self, x):
        x = self.head(x)
        for blk in self.blocks:
            x = blk(x)
        return self.tail(x)


def test_parameter_registration_and_names():
    net = Net()
    names = [n for n, _ in net.named_parameters()]
    assert names == [
        "head.weight",
        "head.bias",
        "blocks.0.fc.weight",
        "blocks.0.fc.bias",
        "blocks.1.fc.weight",
        "blocks.1.fc.bias",
        "tail.0.weight",
        "tail.0.bias",
    ]
    assert len(list(net.parameters())) == 8
    assert len(set(names)) == len(names)


def test_parameters_are_leaf_and_trainable():
    net = Net()
    for p in net.parameters():
        assert isinstance(p, Parameter)
        assert p.is_leaf and p.requires_grad
        assert p.grad_fn is None


def test_missing_attribute_raises():
    net = Net()
    with pytest.raises(AttributeError):
        net.no_such_module


def test_module_list_and_sequential_len():
    net = Net()
    assert len(net.blocks) == 2
    assert len(net.tail) == 1
    assert net.blocks[0] is net.blocks._modules["0"]
    assert list(net.blocks) == [net.blocks[0], net.blocks[1]]


def test_train_eval_propagation():
    net = Net()
    net.eval()
    assert net.training is False
    assert net.head.training is False
    assert net.blocks[0].training is False
    net.train()
    assert net.blocks[1].training is True


def test_zero_grad():
    net = Net()
    x = from_numpy(np.zeros((1, 2), np.float32))
    net(x).sum().backward()
    assert all(p.grad is not None for p in net.parameters())
    net.zero_grad()
    assert all(p.grad is None for p in net.parameters())


def test_module_to_device():
    net = Net()
    net.to("cpu")
    assert all(p.device == Device.cpu() for p in net.parameters())


def test_state_dict_roundtrip():
    import numpy as np

    from mytorch import from_numpy

    src = Net()
    dst = Net()
    # 先把 dst 的权重打乱，确认 load 真的覆盖了
    for name, param in dst.named_parameters():
        param._impl.storage.array[...] = np.full(param.numel, 7.0, dtype=np.float32)

    dst.load_state_dict(src.state_dict())
    for name, param in src.named_parameters():
        np.testing.assert_array_equal(
            dst.state_dict()[name].to_numpy(), param.to_numpy(), err_msg=name
        )

    with pytest.raises(KeyError):
        dst.load_state_dict({})


def test_state_dict_shape_mismatch_raises():
    src = Net()
    dst = Net()
    bad = dict(src.state_dict())
    name = "head.weight"
    bad[name] = from_numpy(np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="shape mismatch"):
        dst.load_state_dict(bad)


def test_forward_smoke():
    net = Net()
    x = from_numpy(np.random.randn(4, 2).astype(np.float32))
    y = net(x)
    assert y.shape == (4, 2)
    y.sum().backward()
    assert all(np.isfinite(p.grad.to_numpy()).all() for p in net.parameters())