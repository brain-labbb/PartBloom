import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from agent_runner import plan_with_audit
from decomposition_audit import validate_audit, required_changes, replan_feedback



def plan(*ids):
    return {'parts': [{'id': i, 'parent': None if k == 0 else ids[0], 'bbox': [[0, 0, 0], [9, 9, 9]]}
                      for k, i in enumerate(ids)]}


def element(name, verdict, **kw):
    return {'element': name, 'motion': 'rotate', 'visible': True, 'count': 1, 'plan_part': None,
            'verdict': verdict, 'merged_into': None, **kw}


def test_validate_audit_rejects_unknown_ids_and_inconsistent_verdicts():
    g = plan('body', 'wheel')
    validate_audit({'elements': [element('wheel', 'separate', plan_part='wheel')]}, g)
    with pytest.raises(ValueError, match='not a plan part id'):
        validate_audit({'elements': [element('door', 'merged', merged_into='cabin')]}, g)
    with pytest.raises(ValueError, match='names no plan_part'):
        validate_audit({'elements': [element('wheel', 'separate')]}, g)
    with pytest.raises(ValueError, match='verdict'):
        validate_audit({'elements': [element('wheel', 'ok')]}, g)
    with pytest.raises(ValueError, match='over_split'):
        validate_audit({'elements': [], 'over_split': [{'parts': ['body']}]}, g)


def test_required_changes_only_for_merged_missing_and_over_split():
    audit = {'elements': [element('wheel', 'separate', plan_part='b'), element('door', 'merged', merged_into='a', count=4),
                          element('hood', 'missing'), element('mirror', 'not_applicable')],
             'over_split': [{'parts': ['a', 'b'], 'reason': 'one hull'}]}
    changes = required_changes(validate_audit(audit, plan('a', 'b')))
    assert len(changes) == 3 and 'door' in changes[0] and '4 instances' in changes[0]
    assert 'hood' in changes[1] and "['a', 'b']" in changes[2]
    assert required_changes({'elements': [element('wheel', 'separate', plan_part='b')]}) == []
    assert 'Previous plan=' in replan_feedback(plan('a'), changes)


def message(obj):
    return {'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': json.dumps(obj)}]}]}


class Client:
    def __init__(self, responses):
        self.responses, self.labels = iter(responses), []

    def call(self, inputs, label, tools=None):
        self.labels.append(label)
        return next(self.responses)


def test_plan_with_audit_replans_until_pass_or_exhausted(tmp_path):
    image = tmp_path / 'in.png'
    Image.new('RGB', (8, 8), 'white').save(image)
    failing = {'elements': [element('door', 'merged', merged_into='body')]}
    passing = {'elements': [element('door', 'separate', plan_part='door')]}
    client = Client([message(plan('body')), message(failing), message(plan('body', 'door')), message(passing)])
    graph = plan_with_audit(client, image, tmp_path, audit_rounds=2)
    assert [p['id'] for p in graph['parts']] == ['body', 'door']
    assert client.labels == ['part_planning', 'decomposition_audit_round0_attempt0', 'part_planning_revised1',
                             'decomposition_audit_round1_attempt0']
    record = json.loads((tmp_path / 'decomposition_audit.json').read_text())
    assert [r['passed'] for r in record] == [False, True]
    # Exhausted: one audit, one replan, the revised plan is used without a second audit.
    out = tmp_path / 'exhausted'
    out.mkdir()
    client = Client([message(plan('body')), message(failing), message(plan('body', 'door'))])
    graph = plan_with_audit(client, image, out, audit_rounds=1)
    assert len(graph['parts']) == 2 and 'exhausted' in json.loads((out / 'decomposition_audit.json').read_text())[-1]['note']
    # Off: a single planning call and no audit file.
    client = Client([message(plan('body'))])
    plan_with_audit(client, image, tmp_path / 'off', 0) if (tmp_path / 'off').mkdir() is None else None
    assert client.labels == ['part_planning'] and not (tmp_path / 'off' / 'decomposition_audit.json').exists()


def test_plan_with_audit_sends_invalid_audit_back_once(tmp_path):
    image = tmp_path / 'in.png'
    Image.new('RGB', (8, 8), 'white').save(image)
    client = Client([message(plan('body')), message({'elements': [element('x', 'nope')]}),
                     message({'elements': []})])
    plan_with_audit(client, image, tmp_path, 1)
    assert client.labels[-2:] == ['decomposition_audit_round0_attempt0', 'decomposition_audit_round0_attempt1']
