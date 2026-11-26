#!/bin/bash

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST="$ROOT/dist"
TARGET="$DIST/authorizer"

cd "$ROOT"

WHEEL="$(find "$DIST/wheels" \
  -name 'agentkernel-0.10.1-*.whl' \
  -print -quit)"

if [[ -z "$WHEEL" ]]; then
    echo "Agent Kernel wheel not found"
    exit 1
fi

rm -rf "$TARGET"
rm -f "$DIST/authorizer.zip"

mkdir -p "$TARGET"

uv pip install \
  --python-version 3.12 \
  --python-platform x86_64-manylinux_2_28 \
  --only-binary :all: \
  --target "$TARGET" \
  "${WHEEL}[aws]"

cp lambda_authorizer.py "$TARGET/"
cp config_serverless.yaml "$TARGET/config.yaml"

find "$TARGET" -type d \
  -name '__pycache__' \
  -prune -exec rm -rf {} +

(
    cd "$TARGET"
    zip -rq "$DIST/authorizer.zip" .
)

echo "Authorizer package created"

ls -lh "$DIST/authorizer.zip"