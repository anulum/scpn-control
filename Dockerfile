# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Control — Container build definition.

# ── Builder stage ──────────────────────────────────────────────────────
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates git && \
    rm -rf /var/lib/apt/lists/*

# The versioned rustup installer is checked against its published digest
# (rustup/archive/1.29.4/x86_64-unknown-linux-gnu/rustup-init.sha256) and
# installs the toolchain rust-toolchain.toml pins; tools/check_rust_toolchain_contract.py
# holds both declarations.
ARG RUSTUP_VERSION=1.29.4
ARG RUSTUP_INIT_SHA256=dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13
ARG RUST_TOOLCHAIN=1.100.1
RUN curl --proto '=https' --tlsv1.2 -sSf \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/x86_64-unknown-linux-gnu/rustup-init" \
        -o /tmp/rustup-init && \
    echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - && \
    chmod +x /tmp/rustup-init && \
    /tmp/rustup-init -y --profile minimal --default-toolchain "${RUST_TOOLCHAIN}" && \
    rm /tmp/rustup-init

ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /build
COPY . .

RUN pip install --require-hashes -r requirements/ci-build.txt -r requirements/ci-interop.txt && \
    cd scpn-control-rs/crates/control-python && maturin build --release && \
    cd /build && python -m build

# ── Runtime stage ──────────────────────────────────────────────────────
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS runtime

COPY --from=builder /build/dist/*.whl /tmp/
COPY --from=builder /build/scpn-control-rs/target/wheels/*.whl /tmp/

RUN pip install --no-cache-dir /tmp/*.whl && rm -rf /tmp/*.whl

WORKDIR /workspace
ENTRYPOINT ["scpn-control"]
CMD ["info"]
