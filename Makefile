# Common commands. Python env and builds are handled by uv (`uv sync`); this just wraps the rest.
.PHONY: sync develop test test-rust test-python play bench watch clean

# Create .venv and build/install the package (editable). Rebuilds when Rust sources change.
sync:
	uv sync

# Fast release build of the extension into .venv (use after Rust edits when iterating).
develop:
	uv sync --no-install-project
	uv run --no-sync maturin develop --release --uv

test: test-rust test-python

test-rust:
	cargo test

test-python: develop
	uv run --no-sync python tests/test_python.py

# Terminal player.
play:
	cargo run --release --bin play

# Steps per second: make bench N=1024
N ?= 256
bench: develop
	uv run --no-sync python examples/bench.py $(N)

# Watch a random agent; pass AGENT=my_agent:act for yours.
watch: develop
	uv run --no-sync python -m tetris.watch $(if $(AGENT),--agent $(AGENT)) $(if $(FPS),--fps $(FPS))

clean:
	cargo clean
	rm -rf python/tetris/*.so python/tetris/__pycache__ python/tetris.egg-info
