from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SECTIONS_DIR = ROOT / "sections"
GENERATED_DIR = ROOT / "generated"
REPO_ROOT = ROOT.parent

CLAUDE_MCP_SKILL_FRONTMATTER = """\
---
name: layout-inference-mcp
description: Infer clean room layouts from mesh scans using the layout-agent-tools MCP server. Use when the user provides mesh_path and wants Claude to create a runs_claude/* workspace, inspect render artifacts, update wall_candidates.json, and produce a final wall layout through MCP tools.
---
"""

CLAUDE_MCP_REFINE_SKILL_FRONTMATTER = """\
---
name: layout-inference-mcp-refine
description: Confirm or correct an approximate room wall layout from another algorithm using the layout-agent-tools MCP server. Use when the user provides mesh_path and prior_layout_path and wants Claude to seed those walls into a runs_claude/* workspace, inspect render artifacts, update wall_candidates.json, and produce a final wall layout through MCP tools.
---
"""


@dataclass(frozen=True)
class PromptVariant:
    name: str
    sections: tuple[Path, ...]
    output: Path
    description: str
    preamble: str = ""


PROMPT_VARIANTS: tuple[PromptVariant, ...] = (
    PromptVariant(
        name="layout_openrouter",
        sections=(
            SECTIONS_DIR / "layout_agent_common.md",
            SECTIONS_DIR / "provider_openrouter.md",
        ),
        output=GENERATED_DIR / "layout_agent_system_prompt_openrouter.txt",
        description="OpenRouter system prompt for the wall-layout agent.",
    ),
    PromptVariant(
        name="layout_claude_mcp",
        sections=(
            SECTIONS_DIR / "layout_agent_common.md",
            SECTIONS_DIR / "provider_claude_mcp.md",
        ),
        output=REPO_ROOT / ".claude" / "skills" / "layout-inference-mcp" / "SKILL.md",
        description="Claude Code skill for the MCP layout agent.",
        preamble=CLAUDE_MCP_SKILL_FRONTMATTER,
    ),
    PromptVariant(
        name="layout_openrouter_refine",
        sections=(
            SECTIONS_DIR / "layout_agent_common_refine.md",
            SECTIONS_DIR / "provider_openrouter.md",
        ),
        output=GENERATED_DIR / "layout_agent_system_prompt_openrouter_refine.txt",
        description="OpenRouter system prompt for refining a layout prior.",
    ),
    PromptVariant(
        name="layout_claude_mcp_refine",
        sections=(
            SECTIONS_DIR / "layout_agent_common_refine.md",
            SECTIONS_DIR / "provider_claude_mcp_refine.md",
        ),
        output=REPO_ROOT / ".claude" / "skills" / "layout-inference-mcp-refine" / "SKILL.md",
        description="Claude Code skill for refining a layout prior through MCP tools.",
        preamble=CLAUDE_MCP_REFINE_SKILL_FRONTMATTER,
    ),
)


def iter_prompt_variants() -> tuple[PromptVariant, ...]:
    return PROMPT_VARIANTS
