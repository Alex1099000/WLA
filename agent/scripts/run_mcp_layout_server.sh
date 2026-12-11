#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

try_python() {
  local python_bin="$1"
  if [[ -x "$python_bin" ]] && "$python_bin" -c "import mcp" >/dev/null 2>&1; then
    exec "$python_bin" "$ROOT/mcp_layout_server.py"
  fi
}

if [[ -n "${LAYOUT_AGENT_PYTHON:-}" ]]; then
  try_python "$LAYOUT_AGENT_PYTHON"
fi
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  try_python "$CONDA_PREFIX/bin/python"
fi

try_python "$ROOT/.venv/bin/python"
if command -v python >/dev/null 2>&1; then
  try_python "$(command -v python)"
fi
if command -v python3 >/dev/null 2>&1; then
  try_python "$(command -v python3)"
fi

echo "Could not find a Python interpreter with the mcp package. Activate the project environment or set LAYOUT_AGENT_PYTHON." >&2
exit 1
