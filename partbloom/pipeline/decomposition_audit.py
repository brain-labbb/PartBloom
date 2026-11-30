"""Decomposition audit gate: checks a part plan against the image before anything is built.

The auditor lists, from the image, every element that moves independently of what it is
mounted on (doors, lids, drawers, wheels, rotating heads...) and maps each one to the plan.
The verdict per element is decided by the model; whether the plan passes is decided here:
every element must be its own part ("separate"), and no rigid body may be split only to
describe its shape ("over_split"). A failing audit sends the Planner back with the required
changes; after `audit_rounds` replans the last plan is used as is and the audit is recorded.

Used by the Agent runner (pipeline/agent_runner.py). Off when audit_rounds is 0.
"""
from __future__ import annotations

import json

VERDICTS = ('separate', 'merged', 'missing', 'not_applicable')
MOTIONS = ('slide', 'rotate', 'free', 'fixed', 'unknown')


def validate_audit(audit: dict, graph: dict) -> dict:
    """Check the auditor's JSON against the plan; raise ValueError with a message the model can act on."""
    if not isinstance(audit, dict) or not isinstance(audit.get('elements'), list):
        raise ValueError('Audit must be a JSON object with an "elements" array')
    ids = {p['id'] for p in graph['parts']}
    for i, e in enumerate(audit['elements']):
        if not isinstance(e, dict) or not e.get('element'):
            raise ValueError(f'elements[{i}] needs a non-empty "element" name')
        if e.get('verdict') not in VERDICTS:
            raise ValueError(f'elements[{i}].verdict must be one of {VERDICTS}')
        if e.get('motion', 'unknown') not in MOTIONS:
            raise ValueError(f'elements[{i}].motion must be one of {MOTIONS}')
        for key in ('plan_part', 'merged_into'):
            value = e.get(key)
            if value is not None and value not in ids:
                raise ValueError(f'elements[{i}].{key} "{value}" is not a plan part id; plan ids: {sorted(ids)}')
        if e['verdict'] == 'separate' and e.get('plan_part') is None:
            raise ValueError(f'elements[{i}] is "separate" but names no plan_part')
        if e['verdict'] == 'merged' and e.get('merged_into') is None:
            raise ValueError(f'elements[{i}] is "merged" but names no merged_into part')
    for i, group in enumerate(audit.get('over_split') or []):
        parts = group.get('parts') if isinstance(group, dict) else None
        if not isinstance(parts, list) or len(parts) < 2 or any(p not in ids for p in parts):
            raise ValueError(f'over_split[{i}].parts must list 2+ plan part ids')
    return audit


def required_changes(audit: dict) -> list[str]:
    """Plain-language changes the Planner must make; empty means the plan passes."""
    changes = []
    for e in audit['elements']:
        count = e.get('count') or 1
        copies = f' (one part per instance, {count} instances; mirror hidden copies)' if count > 1 else ''
        if e['verdict'] == 'merged':
            changes.append(f'"{e["element"]}" is folded into part "{e["merged_into"]}"; make it its own part{copies}.')
        elif e['verdict'] == 'missing':
            changes.append(f'"{e["element"]}" is not in the plan; add it as its own part{copies}.')
    for group in audit.get('over_split') or []:
        changes.append(f'Parts {group["parts"]} are one rigid body split only to describe shape; merge them'
                       + (f' ({group["reason"]})' if group.get('reason') else '') + '.')
    return changes


def replan_feedback(graph: dict, changes: list[str]) -> str:
    return ('Your previous plan was audited against the image and must be revised. Required changes:\n- '
            + '\n- '.join(changes)
            + '\nKeep every other part as planned. Return the complete revised plan JSON in the same format.'
            + '\nPrevious plan=' + json.dumps(graph, ensure_ascii=False))
