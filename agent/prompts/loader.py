from __future__ import annotations

from pathlib import Path

PROMPTS_ROOT = Path(__file__).resolve().parent
GENERATED_PROMPTS_DIR = PROMPTS_ROOT / "generated"
DEFAULT_OPENROUTER_PROMPT_NAME = "layout_agent_system_prompt_openrouter.txt"
DEFAULT_OPENROUTER_REFINE_PROMPT_NAME = "layout_agent_system_prompt_openrouter_refine.txt"


def resolve_system_prompt_path(prompt_path: str | None = None, *, provider: str = "openrouter") -> Path:
    name = (prompt_path or DEFAULT_OPENROUTER_PROMPT_NAME).strip()
    raw = Path(name)
    if raw.is_absolute():
        return raw
    repo_root = PROMPTS_ROOT.parent
    if len(raw.parts) > 1:
        return (repo_root / raw).resolve()
    if provider.strip().lower() == "openrouter" and raw.name in {
        "layout_agent_system_prompt.txt",
        DEFAULT_OPENROUTER_PROMPT_NAME,
    }:
        return (GENERATED_PROMPTS_DIR / DEFAULT_OPENROUTER_PROMPT_NAME).resolve()
    return (GENERATED_PROMPTS_DIR / raw.name).resolve()


def load_system_prompt_text(
    prompt_path: str | None = None,
    *,
    provider: str = "openrouter",
) -> tuple[Path, str]:
    path = resolve_system_prompt_path(prompt_path, provider=provider)
    if not path.exists():
        raise FileNotFoundError(
            f"System prompt file not found: {path}. Run `python -m prompts.compile` first."
        )
    return path, path.read_text(encoding="utf-8")

