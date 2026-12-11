"""Opt-in geometry-first handoff. Existing wall tools; no GT or automatic reconstruction."""
from __future__ import annotations
import math
from typing import Any

PHASE1_GUIDANCE = (
    "Complete the missing boundary section as a whole before recording new walls. "
    "Reuse consistent prior walls without detailed verification; follow physical room geometry, "
    "not frozen endpoints. Compare competing section geometries with a discriminating observation; "
    "do not merely reconfirm a supported surface. Unchanged walls need no re-recording."
)
PHASE2_GUIDANCE = (
    "Correct only localized prior conflicts using the section-level handoff. "
    "Treat proposed endpoints as hypotheses; preserve established new walls and consistent prior. "
    "Do not reconstruct settled sections or audit every prior wall."
)

EXTRA_PHASE2_TOOLS = {'score_wall_support'}


def conflict_entries(args: dict) -> list[dict]:
    return [e for e in args.get('evidence_entries') or []
            if isinstance(e,dict) and e.get('kind') == 'prior_conflict']


def is_conflict_note(args: dict) -> bool:
    return bool(conflict_entries(args))


def validate_conflict(args: dict, walls: list[dict]) -> str | None:
    if args.get('status') != 'accepted' or args.get('best_estimate') is not None:
        return 'A prior_conflict is metadata only: status=accepted, best_estimate omitted/null. The prior stays unchanged.'
    wall = next((w for w in walls if w.get('wall_id') == args.get('wall_id')),None)
    if not wall or wall.get('status') != 'accepted':
        return 'A prior_conflict must name an existing accepted prior wall.'
    for entry in conflict_entries(args):
        if not str(entry.get('note') or '').strip() or not entry.get('source'):
            return 'Each prior_conflict needs an actual tool source and a concise geometric explanation.'
        pts=entry.get('proposed_endpoints')
        if pts is not None:
            try:
                valid=len(pts)==2 and all(len(p)==2 and all(math.isfinite(float(c)) for c in p) for p in pts)
            except (ValueError,TypeError):
                valid=False
            if not valid:
                return 'proposed_endpoints must be two finite XY points, or omitted when unresolved.'
    return None


def correction_refusal(state: dict, args: dict, walls: list[dict]) -> str | None:
    """Keep added walls fixed in phase 2, retaining legacy height/deletion constraints."""
    if not state.get('geometry_first_refine') or state.get('phase') != 'fix_prior':
        return None
    previous=next((w for w in walls if w.get('wall_id')==args.get('wall_id')),None)
    if not previous or previous.get('status')!='accepted' or args.get('status')!='accepted':
        return 'Correct existing accepted prior geometry only. No new walls, deletion or reopening in geometry-first phase 2.'
    estimate=args.get('best_estimate')
    if not isinstance(estimate,dict):
        return 'Provide corrected best_estimate geometry only for a real prior correction.'
    old=previous.get('best_estimate') or {}
    if any(estimate.get(k)!=old.get(k) for k in ['z_min','z_max']):
        return 'Keep prior z_min/z_max exactly. Geometry-first refinement changes XY only; heights are a separate experiment.'
    return None
