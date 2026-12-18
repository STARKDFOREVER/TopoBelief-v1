.PHONY: test debug setup-baselines train-dinov2 train-vjepa2 benchmark clean

export PYTHONPATH := .:$(PYTHONPATH)

PYTHON ?= python3
DEVICE ?= cuda
ENV_TYPE ?= airsim

test:
	$(PYTHON) -m pytest -v tests/

debug:
	$(PYTHON) scripts/debug_pipeline.py device=$(DEVICE) model/jepa=dense_rgb_jepa data.img_height=128 data.img_width=128

setup-baselines:
	bash third_party/setup_official_baselines.sh

train-dinov2:
	$(PYTHON) scripts/collect_data.py +collect_env=$(ENV_TYPE) model/jepa=dinov2_lora data.img_height=224 data.img_width=224
	$(PYTHON) scripts/train_stage1.py device=$(DEVICE) model/jepa=dinov2_lora data.img_height=224 data.img_width=224 data.batch_size=16
	$(PYTHON) scripts/train_stage2.py device=$(DEVICE) model/jepa=dinov2_lora data.img_height=224 data.img_width=224 data.batch_size=16
	$(PYTHON) scripts/train_stage3.py device=$(DEVICE) model/jepa=dinov2_lora data.img_height=224 data.img_width=224 data.batch_size=16

train-vjepa2:
	$(PYTHON) scripts/collect_data.py +collect_env=$(ENV_TYPE) model/jepa=vjepa2_lora data.img_height=224 data.img_width=224
	$(PYTHON) scripts/train_stage1.py device=$(DEVICE) model/jepa=vjepa2_lora data.img_height=224 data.img_width=224 data.batch_size=8
	$(PYTHON) scripts/train_stage2.py device=$(DEVICE) model/jepa=vjepa2_lora data.img_height=224 data.img_width=224 data.batch_size=8
	$(PYTHON) scripts/train_stage3.py device=$(DEVICE) model/jepa=vjepa2_lora data.img_height=224 data.img_width=224 data.batch_size=8

benchmark:
	$(PYTHON) scripts/run_benchmark_suite.py --device $(DEVICE) --env-type $(ENV_TYPE) --episodes 20 --steps 100

clean:
	rm -rf .pytest_cache logs/
