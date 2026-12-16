.PHONY: test debug smoke train-all benchmark clean

export PYTHONPATH := .:$(PYTHONPATH)

PYTHON ?= python3
DEVICE ?= cpu
ENV_TYPE ?= synthetic

test:
	$(PYTHON) -m pytest -v tests/

debug:
	$(PYTHON) scripts/debug_pipeline.py device=$(DEVICE)

smoke:
	$(PYTHON) scripts/collect_data.py device=$(DEVICE) +num_collect_episodes=8 +collect_steps=20 data.img_height=64 data.img_width=64 data.dir=data/smoke_episodes
	$(PYTHON) scripts/train_stage1.py device=$(DEVICE) train.epochs=3 data.batch_size=4 data.num_workers=0 data.img_height=64 data.img_width=64 data.dir=data/smoke_episodes checkpoints.stage1=checkpoints/smoke_stage1.pt
	$(PYTHON) scripts/train_stage2.py device=$(DEVICE) train.epochs=3 data.batch_size=4 data.num_workers=0 data.img_height=64 data.img_width=64 data.dir=data/smoke_episodes checkpoints.stage1=checkpoints/smoke_stage1.pt checkpoints.stage2=checkpoints/smoke_stage2.pt
	$(PYTHON) scripts/train_stage3.py device=$(DEVICE) train.epochs=3 data.batch_size=4 data.num_workers=0 data.img_height=64 data.img_width=64 data.dir=data/smoke_episodes checkpoints.stage1=checkpoints/smoke_stage1.pt checkpoints.stage2=checkpoints/smoke_stage2.pt checkpoints.stage3=checkpoints/smoke_stage3.pt
	$(PYTHON) scripts/run_benchmark_suite.py --device $(DEVICE) --env-type $(ENV_TYPE) --episodes 4 --steps 25 --num-scenarios 4 --ode-steps 2 --out-dir results/smoke_suite --extra-override data.img_height=64 --extra-override data.img_width=64 --extra-override checkpoints.stage2=checkpoints/smoke_stage2.pt --extra-override checkpoints.stage3=checkpoints/smoke_stage3.pt

train-all:
	$(PYTHON) scripts/collect_data.py
	$(PYTHON) scripts/train_stage1.py
	$(PYTHON) scripts/train_stage2.py
	$(PYTHON) scripts/train_stage3.py

benchmark:
	$(PYTHON) scripts/run_benchmark_suite.py --device $(DEVICE) --env-type $(ENV_TYPE) --episodes 20 --steps 80

clean:
	rm -rf .pytest_cache logs/ results/smoke_suite/ checkpoints/smoke_*.pt data/smoke_episodes/
