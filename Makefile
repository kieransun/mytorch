.PHONY: help venv build test bench sanitize data train smoke clean

PYTHON_DEV ?= cpu
WORKDIR ?= workdir
DATA_ZIP ?= data/de-en.zip

# 优先使用项目内的 .venv，其次退回系统 python3
PYTHON ?= $(shell test -x .venv/bin/python && echo .venv/bin/python || echo python3)

help:
	@echo "make venv        创建 .venv 并安装测试依赖"
	@echo "make build       编译 CUDA 扩展 _cuda_backend（需要 nvcc + pybind11）"
	@echo "make test        运行 CPU + CUDA 测试（CUDA 不可用时自动 skip）"
	@echo "make bench       逐算子 + 小 GPT 单步基准（PYTHON_DEV=cuda 测 GPU）"
	@echo "make sanitize    compute-sanitizer memcheck 冒烟（需要 GPU）"
	@echo "make data        下载 IWSLT14 de-en 语料"
	@echo "make train       训练 DecoderLM（PYTHON_DEV=cuda 用 GPU，WORKDIR 指定输出目录）"
	@echo "make smoke       无需数据的小模型端到端训练（CI 用）"

venv:
	python3 -m venv .venv
	.venv/bin/python -m pip install -U pip
	.venv/bin/python -m pip install -r requirements.txt

build:
	PYTHON=$(PYTHON) bash build_cuda.sh

test:
	$(PYTHON) -m pytest tests -q

bench:
	$(PYTHON) scripts/bench.py --device $(PYTHON_DEV)

sanitize:
	compute-sanitizer --tool memcheck $(PYTHON) tests/sanitizer_smoke.py

data:
	$(PYTHON) scripts/download_data.py

train:
	$(PYTHON) scripts/train.py --device $(PYTHON_DEV) --workdir $(WORKDIR) \
		--data_zip $(DATA_ZIP)

smoke:
	rm -rf /tmp/mytorch_smoke
	$(PYTHON) scripts/train.py --synthetic --workdir /tmp/mytorch_smoke \
		--samples_per_epoch 64 --val_samples 16 --max_steps 10 \
		--n_embd 32 --n_head 2 --n_layers 1 --middle_dim 64 --log_every 5

clean:
	rm -rf .pytest_cache .hypothesis build *.egg-info
	find mytorch scripts tests -type d -name __pycache__ -prune -exec rm -rf {} +