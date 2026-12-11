# Every command in this project. Run `make` (or `make help`) to see them. Python env and Rust builds are handled by uv.
.DEFAULT_GOAL := help
.PHONY: help sync develop test test-rust test-python play bench watch train eval rank runs report plot clean

help:  ## show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'
	@echo
	@echo "Options: NAME=label STEPS=n ARGS=\"--flag value\" (train) | RUN=<folder> (eval, plot, watch) | AGENT=module:function, FPS=n, MODEL=best|final|file.keras (watch) | N=n (bench)"

# ---- setup and tests -------------------------------------------------------------------------------------------------
sync:  ## first-time setup: create .venv, build the Rust game, install the package
	uv sync

develop:  ## rebuild the Rust game after editing Rust code (fast release build)
	uv sync --no-install-project
	uv run --no-sync maturin develop --release --uv

test: test-rust test-python  ## run all tests (Rust game, Python bindings, training code)

test-rust:  ## run the Rust tests only
	cargo test

test-python: develop  ## run the Python tests only
	uv run --no-sync python tests/test_python.py
	uv run --no-sync python tests/test_training.py
	uv run --no-sync --with keras --with jax python tests/test_training_loop.py

# ---- play and watch --------------------------------------------------------------------------------------------------
play:  ## play Tetris yourself in the terminal
	cargo run --release --bin play

# tetris.watch cannot pass arguments to the agent, so RUN reaches training.agent through the TETRIS_RUN environment variable.
watch: develop  ## watch an agent play (random by default; AGENT=training.agent:act RUN=<folder> for a trained model)
	$(if $(RUN),TETRIS_RUN=$(RUN)) $(if $(MODEL),TETRIS_MODEL=$(MODEL)) uv run --no-sync python -m tetris.watch $(if $(AGENT),--agent $(AGENT)) $(if $(FPS),--fps $(FPS))

N ?= 256
bench: develop  ## measure how many game steps per second the environment runs (N = number of games)
	uv run --no-sync python examples/bench.py $(N)

# ---- training --------------------------------------------------------------------------------------------------------
# Each run gets its own folder runs/<timestamp>[-NAME]/ and runs/latest points at it. Every setting is a flag:
#   make train NAME=placing STEPS=200000 ARGS="--gamma 0.995 --death 5"      (all flags: python -m training.train --help)
train: develop  ## train an agent; saves model, log and settings in a new runs/ folder
	uv run --no-sync --with keras --with jax python -m training.train $(if $(NAME),--name $(NAME)) $(if $(STEPS),--steps $(STEPS)) $(ARGS)

EVAL_STEPS ?= 3000
eval:  ## test a trained model by playing it greedily; saved in the run's evals.jsonl (RUN=<folder>, default latest; best model, ARGS="--model final --eps 0.01 --seed 5")
	uv run --no-sync --with keras --with jax python -m training.evaluate $(RUN) --steps $(EVAL_STEPS) $(ARGS)

runs:  ## list all training runs: main settings, best model's greedy test, last eval
	uv run --no-sync python -m training.runs

rank:  ## re-test a run's strongest checkpoints on fresh boards and keep the winner as best.keras (RUN=<folder>, default latest; ARGS="--top 4 --games 5000")
	uv run --no-sync --with keras --with jax python -m training.rank $(RUN) $(ARGS)

report:  ## results table of all runs for the paper, as markdown (ARGS="--retest --csv results.csv": re-test best/final on fresh seeds, write CSV)
	uv run --no-sync --with keras --with jax python -m training.report $(ARGS)

plot:  ## live interactive dashboard for a run: open runs/<run>/training.html in a browser (RUN=<folder>, default latest); runs at lowest CPU priority
	nice -n 19 uv run --no-sync python -m training.plot $(RUN) --follow

clean:  ## delete build output (Rust target/ and the compiled module)
	cargo clean
	rm -rf python/tetris/*.so python/tetris/__pycache__ python/tetris.egg-info
