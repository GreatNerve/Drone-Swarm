# train-stageN, continue-stageN and test-N are pattern rules; listing them in .PHONY would disable them.
.PHONY: help install run view view-best view-baseline test tests test-list eval train training run-train \
	train-full train-full-multi train-smoke eval-smoke eval-stage1 eval-stage2 eval-stage3 \
	showcase view-learned eval-heldout eval-noisy eval-dense status quantize eval-filter view-filter eval-robust \
	v2-test v2-view v2-info v2-bench v2-gate1 v2-gate2 v2-gate3 v2-gate4 v2-gate5 v2-train-bptt v2-train v2-train-rl-only \
	v2-benchmark v2-quantize v2-preflight train-session train-noteacher benchmark preflight practice practice-log

PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; \
	elif [ -x .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; \
	else echo python3; fi)
# A separate environment with GPU PyTorch is used for practice when it exists.
GPU_PYTHON := $(shell if [ -x no-push/venv-gpu/Scripts/python.exe ]; then echo no-push/venv-gpu/Scripts/python.exe; 	else echo $(PYTHON); fi)
OUT ?= models/fullday
RUNS := runs
MODELS := models
SEED ?= 0
SEEDS ?= 0 1 2
SEEDS_N ?= 20
HOURS ?= 1
PY_VERSION ?= 3.12
VARIANTS ?= fp32 fp16 int8 int8-dynamic
# Optional: WORKERS=N (worker processes; default CPU count - 1) and DEVICE=auto|cpu|mps|cuda (default auto).
PARALLEL = $(if $(WORKERS),--workers $(WORKERS)) $(if $(DEVICE),--device $(DEVICE))

help:
	@echo "SwarmFlow commands (see the run book at the top of guide.md):"
	@echo "  make preflight            Run FIRST on a new training machine (10-15 min): device and workers, unit"
	@echo "                            tests, the whole pipeline + benchmark with tiny budgets, PASS/FAIL and an"
	@echo "                            estimate of the full run's time"
	@echo "  make training             Full training: stage 1 -> 2 -> 3 for SEED=$(SEED), the best model in"
	@echo "                            models/showcase, then its quantized copies. Ctrl+C stops after the"
	@echo "                            current update; run the same command again to continue exactly there"
	@echo "  make run train            Same training, plus the viewer: live progress, then the best model"
	@echo "                            (same as make run-train)"
	@echo "  make train-session HOURS=2 Train for HOURS (any length), then save and stop; make status shows how to"
	@echo "                            test the saved model; run it again to continue exactly where it stopped"
	@echo "                            Training uses a GPU when present and CPU-1 worker processes; override with"
	@echo "                            WORKERS=N DEVICE=cpu|mps|cuda, e.g. make training WORKERS=8"
	@echo "  make practice OUT=folder  Practice on the GPU in this terminal (recommended), then test the best model;"
	@echo "                            log in folder.log. Run it again to continue. Options: ARGS=\"--close --minutes 30\""
	@echo "  make practice-log OUT=folder  Follow that log from another terminal"
	@echo "  make status               Where every training run stands, and how to continue or test it"
	@echo "  make train-noteacher      Comparison run: the same curriculum with pure PPO (no teacher) in"
	@echo "                            models/noteacher; its status: python -m swarmflow status --models models/noteacher"
	@echo "  make run                  Start the viewer (uses the best model under models/ automatically)"
	@echo ""
	@echo "  make quantize             Small actor-only models of models/showcase/best.pt (VARIANTS=\"$(VARIANTS)\")"
	@echo "  make eval-filter          Showcase model behind the safety filter on 20 development seeds"
	@echo "  make eval-robust          Showcase model with realistic GPS, radio and sensor errors on 20 development seeds"
	@echo "  make view-filter          Viewer with the showcase model behind the safety filter"
	@echo "  make benchmark            Every report number and figure in results/benchmark (held-out test, training"
	@echo "                            seeds, robustness, swarm sizes, curves, deployment); cached, re-run to resume"
	@echo ""
	@echo "  make install              Install/update the Python environment (PY_VERSION=$(PY_VERSION))"
	@echo "  make view-baseline        Start the viewer without any trained model"
	@echo "  make test                 Run the unit tests"
	@echo "  make tests                Pick which numbered validation tests to run (menu)"
	@echo "  make test-N               Run one numbered test, e.g. make test-2"
	@echo ""
	@echo "  make train-full           Same as make training"
	@echo "  make train-full-multi     Training for SEEDS=\"$(SEEDS)\"; the showcase keeps the best seed"
	@echo "  make train-stage1/2/3     Train one curriculum stage for SEED into models/stageN-seedSEED"
	@echo "  make continue-stage1/2/3  Finish an interrupted stage from its latest.pt"
	@echo "  make eval-stage1/2/3      Evaluate a stage's best.pt on 20 development seeds"
	@echo "  make showcase             Test the best model on held-out seeds and store it in models/showcase"
	@echo "  make view-best            Open the viewer with models/showcase/best.pt"
	@echo "  make train-smoke          Tiny run that only checks the training machinery"
	@echo ""
	@echo "  make eval                 Evaluate the predictive baseline"
	@echo "  make eval-heldout         Baseline eval on seeds 100000+ (SEEDS_N=$(SEEDS_N))"
	@echo "  make eval-noisy           Baseline eval with noise 0.05 and dropout 0.1"
	@echo "  make eval-dense           Baseline eval on the dense sphere scenario"

install:
	uv sync --python $(PY_VERSION) --extra dev --extra report --cache-dir .uv-cache

# `make run train` must train with the viewer open instead of starting the viewer and then training.
RUN_AND_TRAIN := $(and $(filter run,$(MAKECMDGOALS)),$(filter train training,$(MAKECMDGOALS)))

ifdef RUN_AND_TRAIN
run train training: run-train
	@:
else
run: view

train: training

training:
	$(PYTHON) -m swarmflow pipeline --seeds $(SEED) $(PARALLEL)
endif

practice:
	PYTHONPATH=src $(GPU_PYTHON) -m swarmflow.practicerun $(OUT) $(ARGS)

practice-log:
	tail -n 30 -f $(OUT).log

preflight:
	$(PYTHON) -m swarmflow preflight $(PARALLEL)

train-session:
	$(PYTHON) -m swarmflow pipeline --seeds $(SEED) --hours $(HOURS) $(PARALLEL)

train-noteacher:
	$(PYTHON) -m swarmflow pipeline --seeds $(SEED) --no-teacher --no-quantize $(PARALLEL)

run-train:
	$(PYTHON) -m swarmflow pipeline --seeds $(SEED) --view $(PARALLEL)

view:
	$(PYTHON) -m swarmflow view

view-baseline:
	$(PYTHON) -m swarmflow view --baseline-only

view-best view-learned:
	$(PYTHON) -m swarmflow view --checkpoint $(MODELS)/showcase/best.pt

test:
	$(PYTHON) -m pytest -q

tests:
	$(PYTHON) -m swarmflow test $(T)

test-list:
	$(PYTHON) -m swarmflow test --list

test-%:
	$(PYTHON) -m swarmflow test $*

eval:
	$(PYTHON) -m swarmflow eval \
		--output $(RUNS)/baseline.json

train-full: training

train-full-multi:
	$(PYTHON) -m swarmflow pipeline --seeds $(SEEDS) $(PARALLEL)

train-stage%:
	$(PYTHON) -m swarmflow train --stage $* --seed $(SEED) $(PARALLEL)

continue-stage%:
	$(PYTHON) -m swarmflow train --stage $* --seed $(SEED) --continue $(PARALLEL)

eval-stage1:
	$(PYTHON) -m swarmflow eval --policy learned \
		--checkpoint $(MODELS)/stage1-seed$(SEED)/best.pt \
		--scenarios hold follow turn agile_leader --seeds $(SEEDS_N) \
		--output $(MODELS)/stage1-seed$(SEED)/dev-evaluation.json

eval-stage2:
	$(PYTHON) -m swarmflow eval --policy learned \
		--checkpoint $(MODELS)/stage2-seed$(SEED)/best.pt \
		--scenarios hold follow turn agile_leader crossing head_on multi_crossing recover_crossing popup manoeuvring drone_failure --seeds $(SEEDS_N) \
		--output $(MODELS)/stage2-seed$(SEED)/dev-evaluation.json

eval-stage3:
	$(PYTHON) -m swarmflow eval --policy learned \
		--checkpoint $(MODELS)/stage3-seed$(SEED)/best.pt \
		--scenarios hold follow crossing head_on double_crossing multi_crossing recover_crossing popup manoeuvring drone_failure turn agile_leader gust slalom dense pillar_field canyon_run terrain_follow --seeds $(SEEDS_N) \
		--output $(MODELS)/stage3-seed$(SEED)/dev-evaluation.json

showcase:
	$(PYTHON) -m swarmflow showcase

status:
	$(PYTHON) -m swarmflow status

quantize:
	$(PYTHON) -m swarmflow quantize --variants $(VARIANTS)

eval-filter:
	$(PYTHON) -m swarmflow eval --policy learned --safety-filter \
		--checkpoint $(MODELS)/showcase/best.pt \
		--scenarios hold follow crossing head_on double_crossing multi_crossing recover_crossing popup manoeuvring drone_failure turn agile_leader gust slalom dense pillar_field canyon_run terrain_follow --seeds $(SEEDS_N) \
		--output $(MODELS)/showcase/dev-evaluation-filter.json

eval-robust:
	$(PYTHON) -m swarmflow eval --policy learned --realistic-sensing \
		--checkpoint $(MODELS)/showcase/best.pt \
		--scenarios hold follow crossing head_on double_crossing multi_crossing recover_crossing popup manoeuvring drone_failure turn agile_leader gust slalom dense pillar_field canyon_run terrain_follow --seeds $(SEEDS_N) \
		--output $(MODELS)/showcase/dev-evaluation-robust.json

benchmark:
	$(PYTHON) -m swarmflow benchmark --seeds $(SEEDS_N) $(if $(WORKERS),--workers $(WORKERS))

view-filter:
	$(PYTHON) -m swarmflow view --safety-filter --checkpoint $(MODELS)/showcase/best.pt

# Swarm-V2 (no-push/plan.md); run book in README.md.
v2-test:
	$(PYTHON) -m pytest -q tests/v2

v2-view:
	$(PYTHON) -m swarmv2 view --demo

v2-info:
	$(PYTHON) -m swarmv2 info

v2-bench:
	$(PYTHON) -m swarmv2 bench

v2-gate1:
	$(PYTHON) -m swarmv2 gate1

V2_BPTT := runs/v2/phase2/bptt.pt
V2_POLICY := models/v2/curriculum/stage4/best.pt
V2_SMOKE := runs/v2/smoke

v2-train-bptt:
	$(PYTHON) -m swarmv2 train-bptt

v2-train:
	$(PYTHON) -m swarmv2 train-ppo $(if $(wildcard $(V2_BPTT)),--init-from $(V2_BPTT))

v2-train-rl-only:
	$(PYTHON) -m swarmv2 train-ppo --rl-only --root models/v2/curriculum_rl_only $(if $(wildcard $(V2_BPTT)),--init-from $(V2_BPTT))

v2-gate2:
	$(PYTHON) -m swarmv2 gate2

v2-gate3:
	$(PYTHON) -m swarmv2 gate3

v2-gate4:
	$(PYTHON) -m swarmv2 gate4 --policy $(V2_POLICY)

v2-gate5:
	$(PYTHON) -m swarmv2 gate5

v2-benchmark:
	$(PYTHON) -m swarmv2 benchmark

v2-quantize:
	$(PYTHON) -m swarmv2 quantize

v2-preflight:
	$(PYTHON) -m pytest -q tests/v2
	$(PYTHON) -m swarmv2 gate1 --smoke
	$(PYTHON) -m swarmv2 train-bptt --smoke --fresh --iterations 2 --checkpoint $(V2_SMOKE)/bptt.pt
	$(PYTHON) -m swarmv2 train-bptt --smoke --iterations 3 --checkpoint $(V2_SMOKE)/bptt.pt
	$(PYTHON) -m swarmv2 gate2 --smoke --checkpoint $(V2_SMOKE)/bptt.pt --out $(V2_SMOKE)/phase2.json
	rm -rf $(V2_SMOKE)/curriculum $(V2_SMOKE)/benchmark
	$(PYTHON) -m swarmv2 train-ppo --smoke --stages 1 --updates 2 --root $(V2_SMOKE)/curriculum --init-from $(V2_SMOKE)/bptt.pt
	$(PYTHON) -m swarmv2 train-ppo --smoke --updates 3 --root $(V2_SMOKE)/curriculum
	$(PYTHON) -m swarmv2 gate3 --smoke --checkpoint $(V2_SMOKE)/curriculum/stage4/best.pt --out $(V2_SMOKE)/phase3.json
	$(PYTHON) -m swarmv2 gate4 --smoke --policy $(V2_SMOKE)/curriculum/stage4/best.pt --out $(V2_SMOKE)/phase4.json
	$(PYTHON) -m swarmv2 gate5 --smoke --out $(V2_SMOKE)/phase5
	$(PYTHON) -m swarmv2 benchmark --episodes 2 --episode-s 1 --checkpoint $(V2_SMOKE)/curriculum/stage4/best.pt \
		--out $(V2_SMOKE)/benchmark
	$(PYTHON) -m swarmv2 quantize --steps 20 --checkpoint $(V2_SMOKE)/curriculum/stage4/best.pt --out $(V2_SMOKE)/quant.json
	@echo "v2 preflight: PASS"

train-smoke:
	$(PYTHON) -m swarmflow train \
		--steps 512 \
		--horizon 64 \
		--epochs 2 \
		--clone-steps 128 \
		--clone-epochs 3 \
		--eval-seeds 1 \
		--scenarios hold follow crossing \
		--output $(RUNS)/my-smoke

eval-smoke:
	$(PYTHON) -m swarmflow eval \
		--policy learned \
		--checkpoint $(RUNS)/my-smoke/best.pt \
		--scenarios follow crossing \
		--seeds 3 \
		--output $(RUNS)/my-smoke/evaluation.json

eval-heldout:
	$(PYTHON) -m swarmflow eval \
		--seeds $(SEEDS_N) \
		--seed-start 100000 \
		--output $(RUNS)/heldout.json

eval-noisy:
	$(PYTHON) -m swarmflow eval \
		--noise 0.05 \
		--dropout 0.1 \
		--output $(RUNS)/noisy.json

eval-dense:
	$(PYTHON) -m swarmflow eval \
		--scenarios dense slalom \
		--obstacles 12 \
		--output $(RUNS)/dense.json
