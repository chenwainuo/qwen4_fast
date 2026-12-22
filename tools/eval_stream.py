"""Single-choice OpenAI chat streams shared by the online evaluators."""
import json
import time


class DecodeStats:
    """Missing usage leaves accuracy valid but invalidates token and rate totals."""

    def __init__(self):
        self.tokens = 0
        self.seconds = 0.0

    def add(self, tokens, seconds):
        if self.tokens is not None:
            self.tokens = None if tokens is None else self.tokens + tokens
        self.seconds += seconds

    @property
    def tps(self):
        return None if self.tokens is None else round(self.tokens / max(self.seconds, 1e-6), 1)


def iter_chat_stream(response):
    """Yield decoded chat events including usage. Exhaust to validate finish and [DONE]."""
    finish = None
    saw_tool_calls = False
    for raw in response:
        line = raw.decode('utf-8').strip()
        if not line or line.startswith((':', 'id:', 'retry:')):
            continue
        if line.startswith('event:') and line[6:].strip() == 'message':
            continue
        if not line.startswith('data:'):
            raise ValueError('Unexpected or error SSE event in chat stream')
        data = line[5:].strip()
        if data == '[DONE]':
            if finish is None:
                raise ValueError('Chat stream ended without finish_reason')
            if finish == 'tool_calls' and not saw_tool_calls:
                raise ValueError('Chat stream finished with tool_calls but supplied none')
            return
        event = json.loads(data)
        if not isinstance(event, dict) or 'error' in event or event.get('type') == 'error':
            raise ValueError('Invalid or error event in chat stream')
        counts = event.get('usage')
        if counts is not None:
            if not isinstance(counts, dict):
                raise ValueError('Invalid chat usage')
            for key in ('completion_tokens', 'prompt_tokens'):
                if key in counts and (type(counts[key]) is not int or counts[key] < 0):
                    raise ValueError(f'Invalid chat usage {key}')
        choices = event.get('choices', [])
        if choices == [] and counts:
            yield event  # OpenAI can send a separate usage chunk after the finish.
            continue
        if finish is not None or not isinstance(choices, list) or len(choices) != 1:
            raise ValueError('Expected a single chat choice before finish')
        choice = choices[0]
        if not isinstance(choice, dict) or 'error' in choice:
            raise ValueError('Invalid chat choice')
        index = choice.get('index', 0)
        if type(index) is not int or index != 0:
            raise ValueError('Expected chat choice index 0')
        finish = choice.get('finish_reason')
        if finish is not None and finish not in ('stop', 'length', 'tool_calls'):
            raise ValueError('Invalid chat finish_reason')
        delta = choice.get('delta', {} if finish else None)
        if not isinstance(delta, dict) or 'error' in delta:
            raise ValueError('Invalid chat delta')
        for field in ('content', 'reasoning_content', 'reasoning'):
            if delta.get(field) is not None and not isinstance(delta[field], str):
                raise ValueError(f'Invalid chat {field}')
        fragments = delta.get('tool_calls')
        if fragments is not None and not isinstance(fragments, list):
            raise ValueError('Invalid chat tool_calls')
        for part in fragments or []:
            saw_tool_calls = True
            if not isinstance(part, dict) or not isinstance(part.get('function'), dict):
                raise ValueError('Invalid chat tool call')
            index = part.get('index', 0)
            if type(index) is not int or index < 0:
                raise ValueError('Invalid chat tool index')
            for key in ('name', 'arguments'):
                value = part['function'].get(key)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f'Invalid chat tool {key}')
        yield event
    raise ValueError('Chat stream reached EOF before [DONE]')


def read_chat_stream(response, start):
    """Assemble a validated chat response with timing from a time.monotonic() start."""
    content, reasoning = [], []
    calls = {}
    usage = {}
    first = finish = None
    for event in iter_chat_stream(response):
        usage.update(event.get('usage') or {})
        if not event.get('choices'):
            continue
        choice = event['choices'][0]
        finish = choice.get('finish_reason')
        delta = choice.get('delta', {})
        text = delta.get('content')
        thought = delta.get('reasoning_content') or delta.get('reasoning')
        fragments = delta.get('tool_calls')
        if first is None and (text or thought or fragments):
            first = time.monotonic()
        if text:
            content.append(text)
        if thought:
            reasoning.append(thought)
        for part in fragments or []:
            index = part.get('index', 0)
            slot = calls.setdefault(index, {
                'id': part.get('id', f'call_{index}'), 'type': 'function',
                'function': {'name': '', 'arguments': ''},
            })
            for key in ('name', 'arguments'):
                slot['function'][key] += part['function'].get(key) or ''

    end = time.monotonic()
    seconds = max(1e-6, end - (first if first is not None else start))
    tokens = usage.get('completion_tokens')
    return {
        'content': ''.join(content), 'reasoning': ''.join(reasoning),
        'tool_calls': [calls[k] for k in sorted(calls)], 'finish_reason': finish,
        'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': tokens,
        'wall_sec': max(1e-6, end - start), 'gen_sec': seconds,
        'ttft_s': (first if first is not None else end) - start,
        'tps': None if tokens is None else round(tokens / seconds, 1),
    }
