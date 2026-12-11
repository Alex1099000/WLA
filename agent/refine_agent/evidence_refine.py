"""Opt-in evidence gates. No GT, model confidence cutoff or hard wall-length heuristic."""
from __future__ import annotations
import math
from typing import Any

TOLERANCE_M = 0.015
GEOMETRY_TOOLS = {'render_topdown_view', 'render_region_topdown'}
PHYSICAL_TOOLS = {'score_wall_support', 'render_room_view'}
EXTRA_PHASE2_TOOLS = PHYSICAL_TOOLS
MAX_REGION_RENDERS = 8

def segment(value: Any):
    if not isinstance(value, dict):
        return None
    pts = value.get('endpoints')
    if pts is None:
        pts = [value.get('left'), value.get('right')]
    try:
        if len(pts) != 2 or any(len(p) != 2 for p in pts):
            return None
        out = [[float(c) for c in p] for p in pts]
        return out if all(math.isfinite(c) for p in out for c in p) else None
    except (TypeError, ValueError):
        return None

def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def same_segment(a, b):
    return bool(a and b and min(max(distance(a[0], b[0]), distance(a[1], b[1])),
                               max(distance(a[0], b[1]), distance(a[1], b[0]))) <= TOLERANCE_M)

def new_spans(old, new):
    """New material beyond an old segment, or the full segment after a lateral move."""
    if not old:
        return [new]
    if same_segment(old, new):
        return []
    if distance(old[0], new[0])+distance(old[1], new[1]) > distance(old[0], new[1])+distance(old[1], new[0]):
        new = [new[1], new[0]]
    length = distance(*old)
    if length < 1e-6:
        return [new]
    u = [(old[1][i]-old[0][i])/length for i in range(2)]
    def projection(p):
        return sum((p[i]-old[0][i])*u[i] for i in range(2))
    def perpendicular(p):
        return abs((p[0]-old[0][0])*u[1]-(p[1]-old[0][1])*u[0])
    if max(perpendicular(p) for p in new) > TOLERANCE_M:
        return [new]
    spans = []
    if projection(new[0]) < -TOLERANCE_M:
        spans.append([new[0], old[0]])
    if projection(new[1]) > length+TOLERANCE_M:
        spans.append([old[1], new[1]])
    # A shortening still needs physical evidence for its new endpoints.
    return spans or [new]

def observe(state: dict, tool: str, args: dict, response: dict) -> None:
    """Remember actual successful observations, not source names asserted by the model."""
    if not state.get('evidence_refine') or tool not in GEOMETRY_TOOLS | PHYSICAL_TOOLS:
        return
    body = response.get('result')
    if 'error' in response or not isinstance(body, dict) or body.get('error') or body.get('status') in {'error', 'failed'}:
        return
    overlays = args.get('wall_overlays') or []
    if tool == 'score_wall_support':
        overlays = [args.get('wall') or {}]
    if not isinstance(overlays, list):
        return
    review = body.get('independent_review') or {}
    observations = state.setdefault('geometry_observations', [])
    for wall in overlays:
        xy = segment(wall)
        if xy is None:
            continue
        wid = str(wall.get('id') or wall.get('wall_id') or '')
        positive = negative = False
        if tool == 'score_wall_support':
            # Zero/missing support is never a positive proof, nor sufficient for deletion.
            try:
                ratio = float(body.get('support_ratio', 0))
                positive = math.isfinite(ratio) and ratio > 0
            except (TypeError, ValueError):
                pass
        elif tool == 'render_room_view':
            endpoint = next((x for x in review.get('endpoints_analysis', [])
                             if isinstance(x, dict) and str(x.get('wall_id')) == wid), {})
            positive = (review.get('answer') == 'yes'
                        and review.get('recommendation') == 'accept_evidence'
                        and not review.get('endpoints_need_change')
                        and endpoint.get('left_endpoint_visible') is True
                        and endpoint.get('right_endpoint_visible') is True
                        and not endpoint.get('needs_change'))
            # A global verdict on several context overlays cannot delete all of them.
            negative = len(overlays) == 1 and review.get('can_rule_out_perimeter_wall') is True
        extra = {}
        if state.get('phase') == 'fix_prior':
            extra = {'z_min': wall.get('z_min'), 'z_max': wall.get('z_max')}
            if tool == 'score_wall_support':
                extra.update(z_range=body.get('z_range') or [args.get('z_min', wall.get('z_min')), args.get('z_max', wall.get('z_max'))],
                             support_ratio=body.get('support_ratio'), supported_segments=body.get('supported_segments'),
                             total_segments=body.get('total_segments'),
                             probe_settings=[args.get('support_half_width', 0.20), args.get('segment_length', 0.25),
                                             args.get('normal_z_max_abs', 0.28), args.get('min_segment_support_area', 0.01)],
                             remove_ceiling=args.get('remove_ceiling', True))
        observations.append({'tool': tool, 'wall_id': wid, 'segment': xy, **extra,
                             'phase': state.get('phase'), 'turn': state.get('tool_call_seq', 0),
                             'positive': positive, 'negative': negative})

def height_refusal(state, old, proposed, observations):
    """Opt-in downward height repair, independent of XY edits; no GT or asserted evidence."""
    if not state.get('phase2_height_refine') or state.get('phase') != 'fix_prior':
        return 'Preserve existing z_min and z_max exactly; height correction is disabled.'
    try:
        floor, ceiling = [float(state['phase2_height_reference'][k]) for k in ['floor_z_p01', 'ceiling_z_p99']]
        old_z, new_z = float(old['z_max']), float(proposed['z_max'])
        valid = (old.get('z_min') == proposed.get('z_min') and ceiling - floor >= 1.5
                 and old_z - new_z >= 0.30 and abs(new_z - ceiling) <= 0.02
                 and same_segment(segment(old), segment(proposed)) and old.get('left') == proposed.get('left')
                 and old.get('right') == proposed.get('right'))
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        return ('Height-only repair requires unchanged XY/z_min, a downward correction of at least 0.30 m, '
                'and z_max at the measured scene p99 (within 0.02 m). No reference means keep the height.')
    lower, upper = [], []
    for o in observations:
        if (o.get('tool') != 'score_wall_support' or o.get('remove_ceiling') is not False
                or not same_segment(o.get('segment'), segment(proposed))):
            continue
        try:
            lo, hi = map(float, o['z_range']); ratio = float(o['support_ratio'])
            if not all(math.isfinite(x) for x in [lo, hi, ratio]) or hi - lo < 0.15:
                continue
            if new_z - 0.45 <= lo < hi <= new_z and hi >= new_z - 0.10:
                coverage = float(o['supported_segments']) / float(o['total_segments'])
                if ratio > 0 and coverage >= 0.5:
                    lower.append((ratio, o.get("probe_settings")))
            if new_z + 0.02 <= lo <= new_z + 0.10 and hi <= old_z and hi >= new_z + 0.20:
                upper.append((ratio, o.get("probe_settings")))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
    if not any(settings is not None and settings == other and above <= 0.05 * below
               for below, settings in lower for above, other in upper):
        return ('Height repair needs full-XY-span support probes just below and above p99: '
                'a supported band below (>=50% segments) and >=20x support drop above. '
                'Use TOP-LEVEL remove_ceiling=false on both probes, identical support settings, '
                'and read supported_segments/total_segments from successful results. '
                'p99 alone, missing top scan, or zero support alone is not enough; keep the old height if uncertain.')
    return None

def refusal(state: dict, args: dict, walls: list[dict]) -> str | None:
    """Gate accepting/editing/deleting final geometry on exact observed spans."""
    if not state.get('evidence_refine'):
        return None
    status = args.get('status')
    wid = str(args.get('wall_id') or '')
    previous = next((w for w in walls if str(w.get('wall_id')) == wid), None)
    if state.get('phase') == 'fix_prior':
        if not previous or previous.get('status') != 'accepted' or status != 'accepted':
            return ('Phase 2 preserves the accepted phase-1 wall set: no new, reopened or deleted walls. '
                    'Correct existing geometry only; do not split a long wall into a chain of returns.')
    # Unresolved new hypotheses can be investigated or discarded conservatively.
    if status in {'candidate', 'need_check'}:
        if previous and previous.get('status') == 'accepted':
            return 'Keep an accepted wall intact while investigating a correction; do not reopen it.'
        return None
    if status == 'rejected' and (not previous or previous.get('status') != 'accepted'):
        return None
    old = segment((previous or {}).get('best_estimate'))
    estimate = args.get('best_estimate') or {}
    proposed = segment(estimate) if status == 'accepted' else old
    if proposed is None:
        return 'Evidence-refine requires explicit endpoints for accepted geometry.'
    if previous and previous.get('status') == 'accepted' and status == 'accepted':
        z = previous.get('best_estimate') or {}
        if any(estimate.get(k) != z.get(k) for k in ['z_min', 'z_max']):
            height_error = height_refusal(state, z, estimate,
                [o for o in state.get('geometry_observations', []) if o.get('phase') == state.get('phase')])
            if height_error:
                return height_error
        if same_segment(old, proposed) and old == proposed and all(estimate.get(k) == z.get(k) for k in ["z_min", "z_max"]):
            return None
    sources = {e.get('source') for e in args.get('evidence_entries', [])
               if isinstance(e, dict) and str(e.get('note') or '').strip()}
    if not sources & GEOMETRY_TOOLS or not sources & PHYSICAL_TOOLS:
        return ('Evidence-refine requires separate nonempty evidence entries from a topdown/crop '
                'and a support probe or room view, covering the geometry being recorded.')
    observations = [o for o in state.get('geometry_observations', [])
                    if o.get('phase') == state.get('phase') and o['tool'] in sources]
    geometry = [o for o in observations if o['tool'] in GEOMETRY_TOOLS
                and o['wall_id'] == wid and same_segment(o['segment'], proposed)]
    height_changed = bool(previous and estimate.get('z_max') != previous.get('best_estimate', {}).get('z_max'))
    if height_changed and "score_wall_support" not in sources:
        return "Cite both height-band score_wall_support observations for a height correction."
    if height_changed:
        geometry = [o for o in geometry if o.get('z_min') == estimate.get('z_min') and o.get('z_max') == estimate.get('z_max')]
    if not geometry:
        return ('First render this exact proposed segment with wall_overlays using the same wall id. '
                'A view of a shorter or shifted wall is not proof for this geometry.')
    physical = [o for o in observations if o['tool'] in PHYSICAL_TOOLS]
    if status == 'rejected':
        if not any(o['negative'] and o['wall_id'] == wid and same_segment(o['segment'], proposed) for o in physical):
            return ('Deleting an accepted wall requires an exact-segment room view with only this wall '
                    'overlay and can_rule_out_perimeter_wall=true; missing support or occlusion is insufficient.')
        return None
    spans = new_spans(old if previous and previous.get('status') == 'accepted' else None, proposed)
    for span in spans:
        if not any(o['positive'] and same_segment(o['segment'], span) for o in physical):
            return ('Probe the exact new/changed span separately before accepting it: '
                    f'{span}. Positive support or a decisive room view with both endpoints visible is required. '
                    'Support on the old wall cannot justify its extension; ambiguous evidence means keep it unchanged.')
    return None
