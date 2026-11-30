"""Agent stage of the PartBloom pipeline: direct 64^3 voxel editing against the TRELLIS 1 voxel target.

Usage (normally through run.py):
    python agent_runner.py --image in.png --out OUT --api-config api.json --voxel-target REFERENCE_VIEWS

Plans parts, orients the voxel target, builds every part (target ops fill by detail priority), then
Reviewer / repair rounds with revert-if-worse on the target fit. This script does NOT run TRELLIS;
it exports each part's dense material (dense_parts.npz) for the refinement stage.
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import shutil
from pathlib import Path

import time
import traceback
import numpy as np
import re
from api_client import Client, response_text, parse_json
from voxel_engine import VoxelCanvas
from render_preview import render_views

from decomposition_audit import validate_audit, required_changes, replan_feedback
import target_guidance
import connectivity
from prompts.definitions import (AUDIT_INSTRUCTIONS, TARGET_NOTE, ORIENT_QUESTION, PROMPT_VERSION,
                                 planner_instructions, builder_instructions, reviewer_instructions, tools)

# The oriented voxel target (target_guidance.py), set by main() after orientation.
TARGET: dict | None = None
TARGET_VIEWS: Path | None = None


def target_bbox():
    if TARGET is None:
        return None
    (x0, y0, z0), (x1, y1, z1) = TARGET['info']['bbox']
    return [[x0, y0, z0], [x1, y1, z1]]


def image_data_url(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        raise ValueError(f"Supported reference image types: PNG, JPEG, WebP; got {mime}")
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def img_content(path: Path, detail: str = "auto") -> dict:
    return {"type": "input_image", "image_url": image_data_url(path), "detail": detail}


def reference_content(path: Path) -> list:
    """The input image, followed by the voxel target views and their note once the target is oriented."""
    content = [img_content(path)]
    if TARGET is not None:
        content += [{"type": "input_text", "text": TARGET_NOTE.format(bbox=target_bbox())}, img_content(TARGET_VIEWS)]
    return content


def describe_state(canvas: VoxelCanvas) -> str:
    return json.dumps(canvas.summary(), ensure_ascii=False)


def dispatch_tool(canvas: VoxelCanvas, name: str, args: dict, allowed_parts: set | None = None) -> dict:
    if name == "inspect_voxel_state":
        return canvas.summary()
    if name != "apply_voxel_edits":
        raise ValueError("Unknown function: " + name)
    edits = args.get('edits', [])
    if not 1 <= len(edits) <= 15:
        raise ValueError("Pass 1..15 edits per call")
    results = []
    for edit in edits:
        try:
            if allowed_parts is not None and edit.get("part") not in allowed_parts:
                raise ValueError("Only edit the assigned planned part(s)")
            results.append({"ok": True, **canvas.apply(edit)})
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            results.append({"ok": False, "error": str(exc), "edit": edit})
    return {"results": results, "state": canvas.summary()}


def run_builder(client: Client, model: str, canvas: VoxelCanvas, image_path: Path,
                out: Path, round_no: int, feedback: dict | None = None,
                previous_preview: Path | None = None, max_api_steps: int = 10,
                graph: dict | None = None, part_id: str | None = None, harness_note: str | None = None) -> None:
    text = (
        f"Builder round={round_no}. "
        "Create a recognizable 3D structural voxel proxy of the image. "
        "Actually CALL apply_voxel_edits; you are editing a persistent voxel canvas. "
        "Aim for the major semantic parts and approximate proportion. "
        f"Current state={describe_state(canvas)}"
    )
    if graph is not None:
        text += "\nImage-derived part plan=" + json.dumps(graph)
    if part_id is not None:
        text += "\nBuild ONLY part " + part_id + ". Other parts are handled separately."
    if feedback is not None:
        text += "\nReviewer identified these issues. Fix them LOCALLY, not by rebuilding everything: " + json.dumps(feedback, ensure_ascii=False)
    if harness_note:
        text += "\n" + harness_note
    text += (f"\nYou have at most {max_api_steps} model requests for this stage, including your final response. "
             "This is a ceiling, not a target. Finish early with a text response without tool calls when done.")
    content = [{"type":"input_text", "text":text}, *reference_content(image_path)]
    if previous_preview is not None:
        content.extend([{"type":"input_text", "text":"Here is the current four-view voxel render (colored by semantic part)."},
                        img_content(previous_preview)])
    inputs = [{"role":"user", "content":content}]
    trace=[]
    for step in range(max_api_steps):
        label=f"builder_round{round_no}_{part_id or 'repair'}_step{step}"
        response = client.call([{"role":"developer","content":builder_instructions()}]+inputs, label, tools())
        inputs.extend(response['output'])
        calls=[item for item in response['output'] if item['type'] == 'function_call']
        if not calls:
            trace.append({"assistant_final": response_text(response)})
            required = {part_id} if part_id else ({p['id'] for p in graph['parts']} if graph else set())
            empty = sorted(pid for pid in required if not canvas.parts.get(pid, np.zeros(0)).any())
            unexpected = sorted(set(canvas.parts) - required) if graph and not part_id else []
            if empty or unexpected:
                feedback_text = (
                    'The stage is NOT complete. Canvas validation failed: '
                    + json.dumps({'empty_or_missing_parts': empty, 'unexpected_parts': unexpected})
                    + '. The apply_voxel_edits tool IS available in this request. '
                    'Your prose or JSON text does not execute edits. Actually call the supplied tool '
                    'to create the missing planned geometry. Use only the supported operations and '
                    'check tool results. Do not claim completion until the assigned parts are nonempty.'
                )
                trace.append({'validation_feedback': feedback_text})
                inputs.append({'role': 'user', 'content': [{'type': 'input_text', 'text': feedback_text}]})
                continue
            break
        for call in calls:
            try:
                args=json.loads(call["arguments"])
                allowed={part_id} if part_id else ({p["id"] for p in graph["parts"]} if graph else None)
                result=dispatch_tool(canvas, call["name"], args, allowed_parts=allowed)
            except Exception as exc:
                result={"ok":False,"error":str(exc)}
            trace.append({"tool": call["name"], "arguments": args if 'args' in locals() else {}, "output": result})
            inputs.append({"type":"function_call_output", "call_id":call["call_id"],
                           "output":json.dumps(result, ensure_ascii=False)})
    else:
        (out/f"builder_round{round_no}_{part_id or 'repair'}.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=2), encoding='utf8')
        raise RuntimeError("Builder exceeded maximum API steps")
    path = out/f"builder_round{round_no}_{part_id or 'repair'}.json"
    path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf8")


def run_reviewer(client: Client, model: str, reference: Path, preview: Path, canvas: VoxelCanvas,
                 out: Path, round_no: int, harness_note: str | None = None) -> dict:
    inputs=[{"role":"user", "content":[*([{"type":"input_text", "text":harness_note}] if harness_note else []),
        {"type":"input_text", "text":"Image 1 is the TARGET object."}, *reference_content(reference),
        {"type":"input_text", "text":"Image 2 is the current Voxel model, four projected views. Review its shape and parts only."},
        img_content(preview),
        {"type":"input_text", "text":"Voxel state="+describe_state(canvas)}
    ]}]
    response=client.call([{"role":"developer","content":reviewer_instructions()}]+inputs, f"review_round{round_no}")
    parsed=parse_json(response_text(response))
    if not isinstance(parsed.get('issues'), list) or len(parsed['issues'])>3:
        raise ValueError('Reviewer must return at most 3 issues')
    (out/f"review_round{round_no}.json").write_text(json.dumps(parsed,ensure_ascii=False,indent=2),encoding='utf8')
    return parsed


def validate_graph(graph):
    parts=graph['parts'];ids=[p['id'] for p in parts]
    if not parts or len(ids)!=len(set(ids)):
        raise ValueError('Need nonempty unique parts')
    for part in parts:
        if not re.fullmatch(r"[A-Za-z][\w-]{0,39}",part['id']):raise ValueError('Invalid part ID')
        if 'joint_type' in part and part['joint_type'] not in ['fixed','revolute','prismatic','unknown']:raise ValueError('Invalid joint type')
        seen={part['id']};parent=part['parent']
        while parent is not None:
            if parent not in ids or parent in seen:raise ValueError('Invalid or cyclic parent')
            seen.add(parent);parent=parts[ids.index(parent)]['parent']
    return graph


def plan_parts(client,reference,out,feedback=None,label='part_planning'):
    text=planner_instructions(target_bbox())+('\n'+feedback if feedback else '')
    response=client.call([{'role':'user','content':[{'type':'input_text','text':text},*reference_content(reference)]}],label)
    graph=validate_graph(parse_json(response_text(response)))
    (out/'part_graph.json').write_text(json.dumps(graph,indent=2))
    return graph


def audit_plan(client,reference,graph,label):
    """One decomposition audit call; invalid JSON is sent back once for correction."""
    inputs=[{'role':'user','content':[{'type':'input_text','text':'Plan to audit='+json.dumps(graph,ensure_ascii=False)},
                                      *reference_content(reference)]}]
    for attempt in range(2):
        response=client.call([{'role':'developer','content':AUDIT_INSTRUCTIONS}]+inputs,f'{label}_attempt{attempt}')
        try:
            return validate_audit(parse_json(response_text(response)),graph)
        except ValueError as exc:
            if attempt:raise
            inputs.extend(response['output'])
            inputs.append({'role':'user','content':[{'type':'input_text','text':f'Invalid audit: {exc}. Return corrected JSON only.'}]})


def plan_with_audit(client,reference,out,audit_rounds):
    """Plan, then audit; a failing audit sends the Planner back up to `audit_rounds` times.
    Writes decomposition_audit.json (every audit and its verdict) when auditing is on."""
    graph=plan_parts(client,reference,out)
    record=[]
    for r in range(audit_rounds):
        audit=audit_plan(client,reference,graph,f'decomposition_audit_round{r}')
        changes=required_changes(audit)
        record.append({'round':r,'audit':audit,'required_changes':changes,'passed':not changes})
        (out/'decomposition_audit.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
        if not changes:break
        graph=plan_parts(client,reference,out,replan_feedback(graph,changes),f'part_planning_revised{r+1}')
    else:
        if audit_rounds and record[-1]['required_changes']:
            record.append({'round':audit_rounds,'note':'audit rounds exhausted; last plan used unaudited'})
            (out/'decomposition_audit.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    return graph


def orient_target(client, reference, views, out):
    """Ask where the object's front faces in the unoriented voxel target (ORIENT_QUESTION) and save the
    target turned so the front faces -Y (target.json, target_surface_64.npy, target_views.png)."""
    first = target_guidance.load(views)
    unoriented = target_guidance.target_views(first, out / 'target_views_unoriented.png')
    inputs = [{'role': 'user', 'content': [{'type': 'input_text', 'text': ORIENT_QUESTION}, img_content(reference),
                                           {'type': 'input_text', 'text': 'Voxel target as drawn (unoriented):'},
                                           img_content(Path(unoriented))]}]
    for attempt in range(2):
        response = client.call(inputs, f'orient_target_attempt{attempt}')
        try:
            answer = parse_json(response_text(response))
            front = str(answer.get('front', '')).strip().upper().replace(' ', '')
            if front not in target_guidance.FRONT_TURNS:
                raise ValueError(f'front must be one of {list(target_guidance.FRONT_TURNS)}')
            break
        except ValueError as exc:
            if attempt:
                raise
            inputs.extend(response['output'])
            inputs.append({'role': 'user', 'content': [{'type': 'input_text', 'text': f'Invalid answer: {exc}. Return the JSON only.'}]})
    k = (first['info']['quarter_turns'] + target_guidance.FRONT_TURNS[front]) % 4
    target = target_guidance.load(views, k)
    target['info']['orientation'] = {'camera_quarter_turns': first['info']['quarter_turns'],
                                     'front_in_unoriented_target': front, 'reason': answer.get('reason', '')}
    target_guidance.save(target, out)
    target_guidance.target_views(target, out / 'target_views.png')
    return target


def revert_if_worse(canvas, graph, r, state, out):
    """Score the round by target fit; undo a repair round that lowered the fit by more than
    REVERT_MARGIN (back to the best round; the next Reviewer and Builder are told which fixes failed)."""
    ids = [p['id'] for p in graph['parts']]
    fit = target_guidance.fit([canvas.parts[n] for n in ids], ids, canvas.target)['fit']
    margin, measure = target_guidance.REVERT_MARGIN, 'fit to the voxel target'
    record = {'round': f'round{r}', 'fit': fit, 'reverted': False}
    best = state.get('best')
    if best is not None and fit < best['fit'] - margin:
        canvas.parts = {n: best['parts'][n].copy() for n in ids}
        canvas.action_log.append({'edit': {'op': 'harness_revert_to_best_round'},
                                  'result': {'from_fit': fit, 'to_fit': best['fit'], 'best_round': best['round']}})
        record.update(reverted=True, restored_round=best['round'], fit_after=best['fit'])
        state['note'] = (f"HARNESS: the last repair lowered the {measure} from {best['fit']:.3f} to "
                         f"{fit:.3f}, so it was undone and the canvas is back to {best['round']}. These fixes failed; "
                         "do not repeat them: " + json.dumps(state.get('last_issues', []), ensure_ascii=False))
    else:
        state['note'] = None
        if best is None or fit > best['fit']:
            state['best'] = {'fit': fit, 'round': f'round{r}', 'parts': {n: canvas.parts[n].copy() for n in ids}}
    state['rounds'].append(record)
    (out / 'target_rounds.json').write_text(json.dumps(state['rounds'], indent=2))


def connect_parts(client, model, canvas, reference, out, round_no, graph, part_id=None):
    """A part left in several face-connected pieces goes back to the Builder
    (connectivity.CONNECT_RETRIES times, CONNECT_STEPS requests each); then the harness keeps each part's
    largest piece and hands the others to the part they touch (connectivity.merge_strays), logged in
    connectivity_autofix.json."""
    scope = [part_id] if part_id else [p['id'] for p in graph['parts']]
    if part_id:  # detail ownership: the parents this part carved may have been split too
        scope += [n for n in connectivity.carved_parents(canvas.ceded, part_id) if n in canvas.parts]
    for attempt in range(1, connectivity.CONNECT_RETRIES + 1):
        issues = connectivity.split_issues(canvas.parts, scope, part_id)
        if not issues:
            return
        run_builder(client, model, canvas, reference, out, f'{round_no}_connect{attempt}',
                    feedback={'source': 'automatic connectivity check, not the Reviewer', 'issues': issues},
                    max_api_steps=max(20, connectivity.CONNECT_STEPS), graph=graph, part_id=part_id)
    if not connectivity.split_issues(canvas.parts, scope):
        return
    moves = connectivity.merge_strays(canvas.parts, scope)
    canvas.action_log.append({'edit': {'op': 'auto_connectivity_merge'}, 'result': moves})
    log = out / 'connectivity_autofix.json'
    history = json.loads(log.read_text()) if log.is_file() else []
    log.write_text(json.dumps(history + [{'round': str(round_no), 'part': part_id, 'moves': moves}], indent=2))


def save_round(canvas,graph,out,reference):
    ids=[p['id'] for p in graph['parts']]
    if set(canvas.parts)!=set(ids):raise ValueError('Canvas parts differ from plan')
    if any(not canvas.parts[pid].any() for pid in ids):raise ValueError('Planned part is empty')
    canvas.parts={pid:canvas.parts[pid] for pid in ids}
    result=canvas.export(out,reference)
    index=json.loads((out/'part_index.json').read_text())
    if [x['part'] for x in index]!=ids:raise ValueError('Export lost a planned part')
    (out/'part_graph.json').write_text(json.dumps(graph,indent=2))
    return result


def publish_round(round_dir, out):
    """Publish the already exported round without repeating export or rendering."""
    for artifact in round_dir.iterdir():
        if artifact.is_file():
            shutil.copy2(artifact, out / artifact.name)
    shutil.copytree(round_dir / 'views', out / 'views_final', dirs_exist_ok=True)


def main():
    global TARGET, TARGET_VIEWS
    p=argparse.ArgumentParser(description="PartBloom Agent: part planning, Builder tools against the voxel target and Reviewer, then voxel export")
    p.add_argument('--image',required=True);p.add_argument('--out',required=True)
    p.add_argument('--model',default='claude-opus-5-5');p.add_argument('--repairs',type=int,default=2,choices=[0,1,2])
    p.add_argument('--reasoning-effort',choices=['low','medium','high'],default='medium')
    p.add_argument('--max-api-steps',type=int,default=10)
    p.add_argument('--repair-max-api-steps',type=int,default=20)
    p.add_argument('--audit-rounds',type=int,default=2,choices=[0,1,2,3],
                   help='decomposition audits of the plan before building; a failing audit replans (0 = off)')
    p.add_argument('--voxel-target',type=Path,required=True,help='reference_views folder (ss_occupancy_64.npy + views.json)')
    p.add_argument('--api-config',type=Path,required=True)
    p.add_argument('--protocol', choices=['responses', 'generate_content', 'anthropic', 'chat_completions', 'claude_code'])
    args=p.parse_args();reference=Path(args.image).resolve();out=Path(args.out).resolve()
    views=args.voxel_target.resolve()
    if not ((views/'ss_occupancy_64.npy').is_file() and (views/'views.json').is_file()):
        p.error('--voxel-target needs a reference_views folder with ss_occupancy_64.npy and views.json')
    if args.max_api_steps < 1 or args.repair_max_api_steps < 1:
        p.error('Build and repair request limits must be positive')
    if not reference.is_file():p.error('Missing RGB input')
    if (out/'part_graph.json').exists():p.error('Output already contains a run; use a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    (out/'prompt_protocol.json').write_text(json.dumps({
        'version':PROMPT_VERSION,'representation':'direct voxel editing; no Agent RLE',
        'planner':planner_instructions('<voxel target extent>'),'builder':builder_instructions(),
        'reviewer':reviewer_instructions(),'tools':tools(),
        'voxel_target':{'views':str(views),'orient_question':ORIENT_QUESTION,'target_note':TARGET_NOTE,
                        'revert_margin':target_guidance.REVERT_MARGIN},
        'decomposition_audit':{'rounds':args.audit_rounds,'auditor':AUDIT_INSTRUCTIONS if args.audit_rounds else None},
        'budgets':{'build_max_api_steps':args.max_api_steps,'repair_max_api_steps':args.repair_max_api_steps,
                   'max_edits_per_call':15}},indent=2))
    client=Client(args.api_config,args.model,out/'api_logs',reasoning_effort=args.reasoning_effort,protocol=args.protocol);canvas=VoxelCanvas();start=time.time()
    status={'model':args.model,'reasoning_effort':args.reasoning_effort,'repairs_limit':args.repairs,'audit_rounds':args.audit_rounds,'input':str(reference),'cost_currency':None,'cost_note':'No verified provider unit prices; raw token usage saved','status':'running'}
    (out/'agent_status.json').write_text(json.dumps(status,indent=2))
    target_state={'best':None,'rounds':[],'note':None,'last_issues':[]}
    try:
        TARGET=orient_target(client,reference,views,out)
        TARGET_VIEWS=out/'target_views.png'
        canvas.target=TARGET
        graph=plan_with_audit(client,reference,out,args.audit_rounds)
        for part in graph['parts']:
            canvas._part(part['id'])
        canvas.plan_parts = graph['parts']  # detail ownership after every edit
        for part in graph['parts']:
            run_builder(client,args.model,canvas,reference,out,0,max_api_steps=args.max_api_steps,graph=graph,part_id=part['id'])
            if not canvas.parts.get(part['id'],np.zeros(0)).any():raise ValueError('Builder left empty part')
            connect_parts(client,args.model,canvas,reference,out,0,graph,part['id'])
        for r in range(args.repairs+1):
            rd=out/'rounds'/f'round{r}';rd.mkdir(parents=True,exist_ok=True)
            revert_if_worse(canvas,graph,r,target_state,out)
            save_round(canvas,graph,rd,reference);preview=Path(render_views(canvas,rd/'views'))
            ids=[q['id'] for q in graph['parts']]
            overlay=target_guidance.overlay([canvas.parts[n] for n in ids],canvas.target,rd/'views'/'target_overlay.png')
            preview=Path(target_guidance.stack(preview,overlay,rd/'views'/'preview_target.png'))
            publish_round(rd,out)
            note={'harness_note':target_state['note']} if target_state['note'] else {}
            review=run_reviewer(client,args.model,reference,preview,canvas,out,r,**note)
            target_state['last_issues']=review['issues']
            if not review['issues'] or r==args.repairs:
                status['repair_rounds']=r;status['final_reviewer']=review;break
            run_builder(client,args.model,canvas,reference,out,r+1,feedback=review,previous_preview=preview,max_api_steps=args.repair_max_api_steps,graph=graph,**note)
            connect_parts(client,args.model,canvas,reference,out,r+1,graph)
        status['status']='complete';status['part_count']=len(graph['parts'])
    except Exception:
        status['status']='failed';status['traceback']=traceback.format_exc();raise
    finally:
        status['seconds']=time.time()-start;status['api_calls']=client.calls
        status['api_seconds']=sum(call['seconds'] for call in client.calls)
        status['non_api_seconds']=max(0,status['seconds']-status['api_seconds'])
        (out/'agent_status.json').write_text(json.dumps(status,indent=2))
        client.close()

if __name__=='__main__':
    main()
