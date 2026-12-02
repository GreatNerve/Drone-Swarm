# train-stageN, continue-stageN and test-N are pattern rules; listing them in .PHONY would disable them.
.PHONY: help install run view view-best view-baseline test tests test-list eval train train-ego train-swarm eval-swarm training run-train v1-run \
	train-traffic eval-traffic view-traffic \
	train-full train-full-multi train-smoke eval-smoke eval-stage1 eval-stage2 eval-stage3 \
	showcase view-learned eval-heldout eval-noisy eval-dense status quantize eval-filter view-filter eval-robust \
	v2-test v2-view v2-view-baseline v2-demo v2-smoke v2-info v2-benchmark v2-train-bptt \
	v2-train-ego-ppo v2-train-ppo v2-train-smoke train-session train-noteacher benchmark preflight

PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; \
	elif [ -x .venv/Scripts/python.exe ]; then echo .venv/Scripts/python.exe; \
	else echo python3; fi)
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
V2_MODEL_DIR ?= models/v2/seed-$(SEED)
V2_DEVICE ?= cpu
V2_THREADS ?= 2
V2_BPTT_WORLDS ?= 128
V2_BPTT_HORIZON ?= 40
V2_BPTT_UPDATES ?= 200
V2_PPO_WORLDS ?= 32
V2_PPO_ROLLOUT ?= 128
V2_PPO_UPDATES ?= 500
V2_SWARM_WORLDS ?= 8
V2_SWARM_ROLLOUT ?= 96
V2_SWARM_UPDATES ?= 240
V2_SWARM_MINIBATCH ?= 64
V2_SWARM_STAGES ?= 3.1 3.2 3.3 3.4
V2_SCENARIO ?= rolling
V2_BPTT_CHECKPOINT = $(V2_MODEL_DIR)/bptt.pt
V2_PPO_CHECKPOINT = $(V2_MODEL_DIR)/ppo.pt
V2_SWARM_CHECKPOINT ?= $(V2_MODEL_DIR)/swarm.pt
V2_TRAFFIC_CHECKPOINT ?= $(V2_MODEL_DIR)/traffic-planner.pt
V2_TRAIN_ARGS = --seed $(SEED) --device $(V2_DEVICE) --threads $(V2_THREADS)

help:
	@echo "Swarm-V2 commands:"
	@echo "  make install              Install the Python environment with uv"
	@echo "  make run                  Fly the trained swarm or baseline (port 8770)"
	@echo "  make train                Run or resume eight-drone PPO for SEED=$(SEED)"
	@echo "  make train-ego            Run or resume single-drone warm-up and PPO"
	@echo "  make eval-swarm           Evaluate the eight-drone checkpoint on validation seeds"
	@echo "  make train-traffic        Train the slot-offset planner from traffic demonstrations"
	@echo "  make eval-traffic         Evaluate the planner on the three traffic courses"
	@echo "  make view-traffic         Fly the learned traffic planner on the mixed course"
	@echo "  make v2-train-smoke       Check training and resume with temporary checkpoints"
	@echo "  make v2-test              Run the Swarm-V2 tests"
	@echo ""
	@echo "SwarmFlow commands (see the run book at the top of guide.md):"
	@echo "  make preflight            Run FIRST on a new training machine (10-15 min): device and workers, unit"
	@echo "                            tests, the whole pipeline + benchmark with tiny budgets, PASS/FAIL and an"
	@echo "                            estimate of the full run's time"
	@echo "  make training             Full training: stage 1 -> 2 -> 3 for SEED=$(SEED), the best model in"
	@echo "                            models/showcase, then its quantized copies. Ctrl+C stops after the"
	@echo "                            current update; run the same command again to continue exactly there"
	@echo "  make run-train            Same training, plus the viewer: live progress, then the best model"
	@echo "  make train-session HOURS=2 Train for HOURS (any length), then save and stop; make status shows how to"
	@echo "                            test the saved model; run it again to continue exactly where it stopped"
	@echo "                            Training uses a GPU when present and CPU-1 worker processes; override with"
	@echo "                            WORKERS=N DEVICE=cpu|mps|cuda, e.g. make training WORKERS=8"
	@echo "  make status               Where every training run stands, and how to continue or test it"
	@echo "  make train-noteacher      Comparison run: the same curriculum with pure PPO (no teacher) in"
	@echo "                            models/noteacher; its status: python -m swarmflow status --models models/noteacher"
	@echo "  make v1-run               Start the SwarmFlow viewer with the best available model"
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

run:
	$(PYTHON) -m swarmv2 view --terrain $(V2_SCENARIO) \
		$(if $(wildcard $(V2_SWARM_CHECKPOINT)),--checkpoint "$(V2_SWARM_CHECKPOINT)",--controller baseline) $(V2_VIEW_ARGS)

v1-run: view

train train-swarm: v2-train-ppo

train-ego: v2-train-ego-ppo

training:
	$(PYTHON) -m swarmflow pipeline --seeds $(SEED) $(PARALLEL)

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

V2_TESTS ?= tests/v2

v2-test:
	$(PYTHON) -m pytest -q $(V2_TESTS)

v2-view:
	$(PYTHON) -m swarmv2 view --demo $(V2_VIEW_ARGS)

v2-view-baseline:
	$(PYTHON) -m swarmv2 view --controller baseline $(V2_VIEW_ARGS)

v2-demo: v2-view-baseline

v2-smoke:
	$(PYTHON) -m swarmv2 smoke

v2-info:
	$(PYTHON) -m swarmv2 info

v2-benchmark:
	$(PYTHON) -m swarmv2.eval benchmark --seed-start 100000 --count 100

v2-train-bptt:
	$(PYTHON) -m swarmv2.train.train_bptt $(V2_TRAIN_ARGS) --worlds $(V2_BPTT_WORLDS) \
		--horizon $(V2_BPTT_HORIZON) --updates $(V2_BPTT_UPDATES) --output "$(V2_BPTT_CHECKPOINT)" \
		$(if $(wildcard $(V2_BPTT_CHECKPOINT)),--resume "$(V2_BPTT_CHECKPOINT)")

v2-train-ego-ppo: v2-train-bptt
	$(PYTHON) -m swarmv2.train.train_ego_ppo $(V2_TRAIN_ARGS) --worlds $(V2_PPO_WORLDS) \
		--rollout $(V2_PPO_ROLLOUT) --updates $(V2_PPO_UPDATES) --output "$(V2_PPO_CHECKPOINT)" \
		$(if $(wildcard $(V2_PPO_CHECKPOINT)),--resume "$(V2_PPO_CHECKPOINT)",--checkpoint "$(V2_BPTT_CHECKPOINT)")

v2-train-smoke:
	$(PYTHON) -m swarmv2.train.preflight

v2-train-ppo:
	@if [ ! -f "$(V2_SWARM_CHECKPOINT)" ] && [ ! -f "$(V2_PPO_CHECKPOINT)" ]; then $(MAKE) v2-train-ego-ppo; fi
	$(PYTHON) -m swarmv2.train.train_ppo $(V2_TRAIN_ARGS) --stages $(V2_SWARM_STAGES) \
		--worlds $(V2_SWARM_WORLDS) --rollout $(V2_SWARM_ROLLOUT) --minibatch $(V2_SWARM_MINIBATCH) \
		--updates-per-stage $(V2_SWARM_UPDATES) --output "$(V2_SWARM_CHECKPOINT)" \
		$(if $(wildcard $(V2_SWARM_CHECKPOINT)),--resume "$(V2_SWARM_CHECKPOINT)",--ego-checkpoint "$(V2_PPO_CHECKPOINT)")

eval-swarm:
	$(PYTHON) -m swarmv2.eval.swarm "$(V2_SWARM_CHECKPOINT)" --device $(V2_DEVICE) --threads $(V2_THREADS) $(V2_EVAL_ARGS)

train-traffic:
	$(PYTHON) -m swarmv2.train.train_traffic $(V2_TRAIN_ARGS) --output "$(V2_TRAFFIC_CHECKPOINT)" $(V2_TRAFFIC_TRAIN_ARGS)

eval-traffic:
	$(PYTHON) -m swarmv2.eval.swarm "$(V2_TRAFFIC_CHECKPOINT)" --controller traffic-planner \
		--device $(V2_DEVICE) --threads $(V2_THREADS) $(V2_EVAL_ARGS)

view-traffic: V2_SCENARIO = mixed
view-traffic:
	$(PYTHON) -m swarmv2 view --traffic-planner "$(V2_TRAFFIC_CHECKPOINT)" --terrain $(V2_SCENARIO) $(V2_VIEW_ARGS)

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
