#!/usr/bin/env bash
# Start the refine-agent MCP server with the Python in LAYOUT_AGENT_PYTHON (must have `mcp`).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/.."
PY="${LAYOUT_AGENT_PYTHON:-python}"
if ! "$PY" -c "import mcp" >/dev/null 2>&1; then
  echo "Could not import mcp with $PY. Activate the project environment or set LAYOUT_AGENT_PYTHON." >&2
  exit 1
fi
exec "$PY" "$HERE/mcp_layout_server.py"
