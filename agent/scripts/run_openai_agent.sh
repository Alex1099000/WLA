#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
exec "${LAYOUT_AGENT_PYTHON:-python}" "$ROOT/openai_agent.py" "$@"
