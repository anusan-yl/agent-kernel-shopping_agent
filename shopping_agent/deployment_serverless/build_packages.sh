#!/bin/bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"

cd "$ROOT"

mkdir -p "$DIST/wheels"

# Build Agent Kernel from local source

uv build --wheel \
    --out-dir "$DIST/wheels" \
    ../ak-py

uv build --wheel \
    --out-dir "$DIST/wheels" \
    .

WHEEL="$(find "$DIST/wheels" \
    -name 'agentkernel-0.10.1-*.whl' \
    -print -quit)"

if [[ -z "$WHEEL" ]]; then
    echo "Agent Kernel wheel not found"
    exit 1
fi

echo "Using Agent Kernel wheel: $WHEEL"

SHOPPING_WHEEL="$(find "$DIST/wheels" \
    -name 'shopping_agent-*.whl' \
    -print -quit)"

if [[ -z "$SHOPPING_WHEEL" ]]; then
    echo "Shopping agent wheel not found"
    exit 1
fi

# Request and response handlers

for component in request_handler response_handler
do
    TARGET="$DIST/$component"

    rm -rf "$TARGET"
    rm -f "$DIST/${component}.zip"

    mkdir -p "$TARGET"

    uv pip install \
        --python-version 3.12 \
        --python-platform x86_64-manylinux_2_28 \
        --only-binary :all: \
        --target "$TARGET" \
        "${WHEEL}[aws]"

    cp "lambda_${component}.py" "$TARGET/"

    cp config_serverless.yaml "$TARGET/config.yaml"

    find "$TARGET" -type d \
        -name '__pycache__' \
        -prune -exec rm -rf {} +

    (
        cd "$TARGET"
        zip -rq "$DIST/${component}.zip" .
    )

    echo "$component package created"
done


# Agent runner

TARGET="$DIST/agent_runner/data"

rm -rf "$DIST/agent_runner"

mkdir -p "$TARGET"

uv pip install \
    --python-version 3.12 \
    --python-platform x86_64-manylinux_2_28 \
    --only-binary :all: \
    --target "$TARGET" \
    "${WHEEL}[aws,openai]"

uv pip install \
    --target "$TARGET" \
    --no-deps \
    "$SHOPPING_WHEEL"

cp lambda_agent_runner.py "$TARGET/"

cp config_serverless.yaml "$TARGET/config.yaml"

find "$TARGET" -type d \
    -name '__pycache__' \
    -prune -exec rm -rf {} +

cp deployment_serverless/Dockerfile.agent_runner \
    "$DIST/agent_runner/Dockerfile"

echo "All Lambda packages created successfully"

du -sh "$DIST"/*