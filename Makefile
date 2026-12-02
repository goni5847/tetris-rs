# Common commands. The Python side lives in .venv (make venv).
VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: venv develop test test-rust test-python play bench watch clean

venv:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -q maturin numpy

# Build the Rust extension and install the package in editable mode.
develop:
	$(VENV)/bin/maturin develop --release

test: test-rust test-python

test-rust:
	cargo test

test-python: develop
	$(PY) tests/test_python.py

# Terminal player.
play:
	cargo run --release --bin play

# Steps per second: make bench N=1024
N ?= 256
bench: develop
	$(PY) examples/bench.py $(N)

# Watch a random agent; pass AGENT=my_agent:act for yours.
watch: develop
	$(PY) -m tetris.watch $(if $(AGENT),--agent $(AGENT))

clean:
	cargo clean
	rm -rf python/tetris/*.so python/tetris/__pycache__ python/tetris.egg-info
