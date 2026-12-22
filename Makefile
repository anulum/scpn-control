# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Build and verification commands.

.PHONY: test test-rust test-all lint fmt bandit sast preflight preflight-fast docs docs-build docs-api-native docs-api-rust docs-api-studio bench bench-rust bench-native-handoff bridge build install-hooks docker-build docker-run clean

test:
	pytest tests/ -v --cov=scpn_control --cov-report=term --cov-fail-under=100

test-rust:
	cd scpn-control-rs && cargo test --workspace

test-all: test test-rust

lint:
	ruff check src/scpn_control/
	ruff check --extend-ignore D tests/ tools/ validation/
	ruff check validation/control_benchmark_suite.py tests/test_control_benchmark_suite.py
	ruff format --check validation/control_benchmark_suite.py
	ruff format --check src/ tests/ tools/ validation/
	python tools/check_docstring_debt.py
	python tools/complexity_ratchet.py
	python tools/check_python_lint_contract.py
	python tools/check_changelog_sync.py
	python tools/check_source_headers.py
	python tools/check_competitive_evidence.py
	python tools/check_benchmark_producers.py
	python tools/run_docstring_gate.py
	python tools/check_api_contracts.py

fmt:
	ruff check --fix src/ tests/
	ruff format src/ tests/ tools/ validation/
	cd scpn-control-rs && cargo fmt

bandit:
	bandit -r src/scpn_control/ -c pyproject.toml -q

sast: bandit

preflight:
	python tools/preflight.py

preflight-fast:
	python tools/preflight.py --no-tests

docs:
	mkdocs serve

docs-build: docs-api-native docs-api-rust docs-api-studio
	mkdocs build --strict

docs-api-native:
	python tools/generate_native_api_reference.py --check

docs-api-rust:
	cd scpn-control-rs && RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc --workspace --all-features --no-deps

docs-api-studio:
	cd studio-web && pnpm docs:api

bench:
	scpn-control benchmark --n-bench 5000

bench-rust:
	cd scpn-control-rs && cargo bench --workspace

bench-native-handoff:
	PYTHONPATH=src .venv/bin/python tools/run_recorded_benchmark.py --family native-handoff --artifact report=artifacts/benchmarks/native_handoff_comparison.json --artifact markdown=artifacts/benchmarks/native_handoff_comparison.md -- .venv/bin/python scripts/benchmark_native_handoff.py --steps 5000 --tick-interval-s 0.0001 --transport-backend std --json-out artifacts/benchmarks/native_handoff_comparison.json --markdown-out artifacts/benchmarks/native_handoff_comparison.md

bridge:
	cd scpn-control-rs/crates/control-python && maturin develop --release

bridge-io-uring:
	cd scpn-control-rs/crates/control-python && maturin develop --release --features io-uring

build:
	python tools/build_release_artifacts.py

install-hooks:
	git config core.hooksPath .githooks
	@echo "Git hooks installed (.githooks/pre-push)"

docker-build:
	docker build -t scpn-control:latest .

docker-run:
	docker run --rm -it scpn-control:latest

clean:
	rm -rf dist/ build/ *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	cd scpn-control-rs && cargo clean
