PYTHON ?= $(shell if command -v python3 >/dev/null 2>&1; then echo python3; elif command -v py >/dev/null 2>&1; then echo py; else echo python; fi)

.PHONY: help test check-env gate1-wellsafe-v35 gate1a-cascade-v35 model-preflight-v35 audit-gates

help:
	@echo "V3.5 active evidence-tier validation; V3.4 is historical audit only"
	@echo "  make test                    Run all statistical and negative evidence tests"
	@echo "  make gate1-wellsafe-v35      Run real Replogle descriptive baseline"
	@echo "  make gate1a-cascade-v35      Run public-table dual-track baseline"
	@echo "  make model-preflight-v35     Return BLOCKED unless real prerequisites exist"
	@echo "See docs/20 for Apptainer/Slurm setup and image locking."

test:
	uv run --offline --no-project --python 3.12 --with anndata --with pyarrow --with pytest --with matplotlib --with scipy --with pandas --with numpy python -m pytest -q tests/

check-env:
	uv run --offline --no-project --python 3.12 --with pyyaml --with pandas --with scipy --with numpy python -m scripts.check_env

audit-gates:
	$(PYTHON) -m scripts.evaluate_gate --help

gate1-wellsafe-v35:
	$(PYTHON) -m projects.regulon_rank_cp.scripts.run_gate1_replogle_v35 --data-dir "$${AI4S_DATA_DIR:-./data}" --out "$${AI4S_CACHE_DIR:-./.cache_local}/wellsafe_replogle_baseline_v3_5.json"
	$(PYTHON) -m scripts.evaluate_gate --project wellsafe_cell --gate gate_1_real_replogle_baseline_v3_5 --metrics "$${AI4S_CACHE_DIR:-./.cache_local}/wellsafe_replogle_baseline_v3_5.json"

gate1a-cascade-v35:
	$(PYTHON) -m projects.topo_expr_rc.scripts.run_gate1_v35_cpu --data-dir "$${AI4S_DATA_DIR:-./data}" --a4-json outputs/cascade_a4.json --coverage-sweep outputs/coverage_sweep.json --out "$${AI4S_CACHE_DIR:-./.cache_local}/cascade_gate1a_v3_5.json"
	$(PYTHON) -m scripts.evaluate_gate --project cascade_crc --gate gate_1a_v3_5_cpu_dual_track --metrics "$${AI4S_CACHE_DIR:-./.cache_local}/cascade_gate1a_v3_5.json"

model-preflight-v35:
	-$(PYTHON) -m projects.regulon_rank_cp.scripts.run_gate1_frozen_model_confirmation_v35 --out "$${AI4S_CACHE_DIR:-./.cache_local}/wellsafe_model_blocked.json"
	-$(PYTHON) -m projects.topo_expr_rc.scripts.run_gate1b_real_solublempnn_v35 --out "$${AI4S_CACHE_DIR:-./.cache_local}/solublempnn_blocked.json"
