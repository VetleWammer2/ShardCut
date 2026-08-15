#!/usr/bin/env bash
set -euo pipefail

python -m pytest -m integration tests/integration
