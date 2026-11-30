"""Claude Code CLI adapter: one model turn per `claude -p` run under the logged-in account.

Claude Code executes its own tools, so the harness tools are not exposed as native tools.
Each call replays the whole conversation as one user message (images kept inline) and asks
for the next assistant turn through Claude Code structured output: tool calls, or final text.
The harness still executes every tool call and counts one request per call.
"""
import json
import os
import subprocess
import tempfile
import time

from .anthropic import make_payload

TURN_NOTE = (
    "\n\n# Tool calling protocol\n"
    "You cannot call tools natively here. Your reply is ONE assistant turn written to the "
    "structured output: put the function calls you make in this turn in `tool_calls`, in "
    "execution order, and put any prose in `text`. The harness executes the calls and returns "
    "their results in the next request, so `text` is written before any call runs. A turn with an empty `tool_calls` list is your final "
    "response without tool calls. Available functions:\n"
)


def tool_schema(tools):
    variants = [{'type': 'object', 'additionalProperties': False, 'required': ['name', 'arguments'],
                 'properties': {'name': {'const': t['name']}, 'arguments': t['parameters']}}
                for t in tools]
    return {'type': 'object', 'additionalProperties': False, 'required': ['text', 'tool_calls'],
            'properties': {'text': {'type': 'string'},
                           'tool_calls': {'type': 'array', 'items': {'anyOf': variants}}}}


def flatten(messages, tools):
    """Render the replayed conversation as one user message, keeping images in place."""
    blocks = []

    def text(value):
        if blocks and blocks[-1]['type'] == 'text':
            blocks[-1]['text'] += '\n' + value
        else:
            blocks.append({'type': 'text', 'text': value})

    if len(messages) > 1 or messages[-1]['role'] != 'user':
        text('# Conversation so far (replayed transcript)')
    for message in messages:
        if len(messages) > 1:
            text(f"\n## {message['role'].upper()}")
        for block in message['content']:
            kind = block['type']
            if kind == 'text':
                text(block['text'])
            elif kind == 'image':
                blocks.append(block)
            elif kind == 'tool_use':
                text(f"[function call id={block['id']}] {block['name']}("
                     + json.dumps(block['input'], ensure_ascii=False) + ')')
            elif kind == 'tool_result':
                text(f"[function result id={block['tool_use_id']}] {block['content']}")
            else:
                raise ValueError('Unsupported replay block ' + kind)
    if len(messages) > 1:
        text('\n# Now write the next ASSISTANT turn.' if tools else
             '\n# Now write the next ASSISTANT reply.')
    return blocks


class Adapter:
    name = 'claude_code'
    timeout = 1800

    def configure(self, fields):
        self.binary = fields.get('binary', 'claude')
        self.timeout = fields.get('timeout', self.timeout)

    def payload(self, inputs, tools, model, effort):
        wire = make_payload(inputs, tools)
        system = '\n'.join(b['text'] for b in wire.get('system', []))
        if tools:
            system += TURN_NOTE + json.dumps([{k: t[k] for k in ('name', 'description', 'parameters')}
                                              for t in tools], indent=1)
        payload = {'model': model, 'effort': effort, 'system': system or 'You are a helpful assistant.',
                   'content': flatten(wire['messages'], tools)}
        if tools:
            payload['json_schema'] = tool_schema(tools)
        return payload

    def send(self, session, base, key, model, payload, trace):
        command = [getattr(self, 'binary', 'claude'), '-p', '--input-format', 'stream-json',
                   '--output-format', 'stream-json', '--verbose', '--model', model,
                   '--effort', payload['effort'], '--tools', '', '--system-prompt', payload['system'],
                   '--no-session-persistence', '--strict-mcp-config', '--setting-sources', '',
                   '--exclude-dynamic-system-prompt-sections']
        if 'json_schema' in payload:
            command += ['--json-schema', json.dumps(payload['json_schema'])]
        message = {'type': 'user', 'message': {'role': 'user', 'content': payload['content']}}
        with tempfile.TemporaryDirectory(prefix='partbloom_cc_') as cwd:
            proc = subprocess.run(command, input=json.dumps(message) + '\n', capture_output=True,
                                  text=True, cwd=cwd, timeout=self.timeout, env=os.environ.copy())
        trace.write_text(proc.stdout + ('\n# STDERR\n' + proc.stderr if proc.stderr else ''))
        result = None
        for line in proc.stdout.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get('type') == 'result':
                result = event
        if proc.returncode != 0 or result is None or result.get('is_error'):
            raise RuntimeError(f'claude CLI exit {proc.returncode}: '
                               + (json.dumps(result)[:1500] if result else proc.stderr[-1500:]))
        result['_structured_requested'] = 'json_schema' in payload
        return result

    def normalize(self, raw, model, label):
        returned = list(raw.get('modelUsage') or {})
        if returned and model not in returned:
            raise RuntimeError('Requested model mismatch: ' + str(returned))
        structured = raw.get('structured_output')
        if structured is None and raw.get('_structured_requested'):
            raise RuntimeError('Missing structured output')
        if structured is None:
            text, calls = raw.get('result', ''), []
        else:
            text, calls = structured.get('text', ''), structured.get('tool_calls', [])
        output = [{'type': 'message', 'role': 'assistant',
                   'content': [{'type': 'output_text', 'text': text}] if text else []}]
        stamp = int(time.time() * 1000)
        for index, call in enumerate(calls):
            output.append({'type': 'function_call', 'call_id': f'cc_{stamp}_{index}',
                           'name': call['name'], 'arguments': json.dumps(call.get('arguments', {}))})
        if structured is None and not text:
            raise RuntimeError('Claude Code returned empty content')
        return {'model': model, 'provider_model': ','.join(returned) or None, 'output': output,
                'usage': raw.get('usage'), 'cost_usd_list_price': raw.get('total_cost_usd')}
