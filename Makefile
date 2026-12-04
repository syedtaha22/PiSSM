.PHONY: setup setup-orch engine proto test test-fast lint format bench synthetic \
	dashboard clean

# Install the package, then the dashboard.
setup-orch: setup
	$(MAKE) dashboard

# Generate the protocol stubs, install the package and compile the engine for
# this machine.
setup:
	pip install grpcio-tools
	$(MAKE) proto
	pip install .
	$(MAKE) engine

# Compile the inference engine for this machine. The library is cached by a
# hash of its sources and the CPU's feature flags, so this only needs to run
# again after the sources or the hardware change.
engine:
	python3 -c "from inference import native; print(native.build_library())"

proto:
	bash scripts/generate_proto.sh

test: proto
	python3 -m pytest tests/ -v

# Skip the tests that start separate processes.
test-fast: proto
	python3 -m pytest tests/ -v --ignore=tests/integration/test_processes.py

CPP_FILES = $(shell find engine -name '*.cpp' -o -name '*.hpp' -o -name '*.h' | grep -v build/)

lint:
	ruff check .
	black --check .
	clang-format --dry-run -Werror $(CPP_FILES)

format:
	black .
	clang-format -i $(CPP_FILES)

# Benchmark the engine on a synthetic checkpoint of a real model's shape.
# Override MODEL (see inference/synthetic.py for the names).
MODEL ?= mamba-130m
synthetic:
	python3 scripts/make_synthetic_checkpoint.py $(MODEL) checkpoints/synth-$(MODEL)

bench: synthetic
	python3 scripts/benchmark_engine.py checkpoints/synth-$(MODEL) --quant q8 q4 --threads 1 4

# Rebuilds the dashboard unconditionally.
dashboard:
	cd dashboard && npm install && npm run build

clean:
	rm -rvf proto/generated/
	rm -rvf build/ *.egg-info/ engine/build/
	rm -rvf dashboard/out/ dashboard/.next/
	find . -type d -name __pycache__ -exec rm -rvf {} +
