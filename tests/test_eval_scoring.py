"""Offline regression checks for online evaluation and shared scoring."""
import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from tools import eval_accuracy as native, eval_accuracy_a2a as a2a, eval_quality_suite as suite


def data(event):
    return b'data: ' + json.dumps(event).encode() + b'\n\n'


def chunk(finish=None, **delta):
    return data({'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})


ANSWER = chunk(content='Answer: A')
STOP = chunk('stop')
DONE = b'data: [DONE]\n\n'
USAGE = {'prompt_tokens': 5, 'completion_tokens': 7}


class StreamTests(unittest.TestCase):
    def quality(self):
        return suite.chat_completion_stream('http://mock.invalid/v1', 'model', [])

    def accuracy(self):
        return a2a.chat_complete('http://mock.invalid', '', 'model', 'question', 32)

    def test_both_clients_reject_incomplete_error_and_malformed_streams(self):
        error = data({'error': {'message': 'engine failed'}})
        for body in (
            b'', ANSWER, ANSWER + STOP, ANSWER + DONE, DONE,
            error, error + DONE, ANSWER + error + STOP + DONE, ANSWER + STOP + error + DONE,
            b'event: error\n' + ANSWER + STOP + DONE,
            ANSWER + b'data: {\n\n' + STOP + DONE, ANSWER + STOP + b'data: [DONE',
            ANSWER + chunk('error') + DONE, ANSWER + chunk('') + DONE,
            ANSWER + chunk(1) + DONE, ANSWER + chunk('tool_calls') + DONE,
            ANSWER + STOP + STOP + DONE, STOP + ANSWER + DONE,
            data({'choices': [{'finish_reason': 'stop', 'delta': []}]}) + DONE,
            data({'choices': [{'index': 1, 'finish_reason': 'stop'}]}) + DONE,
            data({'choices': [{'index': False, 'finish_reason': 'stop'}]}) + DONE,
            data({'type': 'error', 'choices': [{'finish_reason': 'stop'}]}) + DONE,
            ANSWER + STOP + data({'usage': {'completion_tokens': True}}) + DONE,
        ):
            for client in (self.quality, self.accuracy):
                with self.subTest(client=client.__name__, body=body), \
                        patch('urllib.request.urlopen', return_value=io.BytesIO(body)), \
                        self.assertRaises(ValueError):
                    client()

    def test_combined_and_separate_usage_chunks(self):
        prefix = b': keep-alive\n\n' + chunk(reasoning_content='thinking') + ANSWER
        for ending in (data({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': USAGE}),
                       STOP + data({'choices': [], 'usage': USAGE})):
            body = prefix + ending + DONE
            with patch('urllib.request.urlopen', side_effect=[io.BytesIO(body), io.BytesIO(body)]):
                result = self.quality()
                self.assertEqual(result['reasoning'], 'thinking')
                self.assertEqual(result['finish_reason'], 'stop')
                self.assertEqual(result['prompt_tokens'], 5)
                self.assertEqual(result['completion_tokens'], 7)
                self.assertEqual(self.accuracy()[:2], ('Answer: A', 7))

    def test_truncated_formal_answer_is_not_scored_as_complete(self):
        response = ('#### 12', 4, 0.1, 0.2, 'length')
        sample = {'question': 'q', 'answer': '#### 12'}
        with patch.object(a2a, 'load_gsm8k', return_value=[sample]), \
                patch.object(a2a, 'chat_complete', return_value=response), redirect_stdout(io.StringIO()):
            result = a2a.run_gsm8k('http://mock.invalid', '', 'model', 1, 32)
        self.assertEqual(result['passed'], 0)
        self.assertEqual(result['details'][0]['finish_reason'], 'length')
        self.assertEqual(result['details'][0]['diagnostic_pred'], '12')

    def test_bfcl_irrelevance_needs_a_completed_response(self):
        row = json.dumps({'id': 'q', 'function': [], 'question': [[]], 'ground_truth': []})
        for last, expected in ((STOP, 1), (chunk('length'), 0), (data({'error': {}}), None)):
            replies = [io.BytesIO(STOP + DONE) for _ in range(4)] + [io.BytesIO(last + DONE)]
            with self.subTest(last=last), patch.object(suite, 'hf_hub_download', return_value='fixture'), \
                    patch('builtins.open', side_effect=lambda *a, **kw: io.StringIO(row)), \
                    patch('urllib.request.urlopen', side_effect=replies), redirect_stdout(io.StringIO()):
                if expected is None:
                    with self.assertRaises(ValueError):
                        suite.run_bfcl('http://mock.invalid', 'model', 32, 'low')
                else:
                    result = suite.run_bfcl('http://mock.invalid', 'model', 32, 'low')
                    self.assertEqual(result['categories']['irrelevance']['passed'], expected)
                    self.assertIsNone(result['avg_tps'])

    def test_fragmented_tool_call_without_usage(self):
        body = chunk(tool_calls=[{'index': 0, 'function': {'name': 'pick', 'arguments': '{"v":'}}])
        body += chunk('tool_calls', tool_calls=[{'index': 0, 'function': {'arguments': '1}'}}]) + DONE
        with patch('urllib.request.urlopen', return_value=io.BytesIO(body)):
            result = self.quality()
        self.assertTrue(suite.grade_bfcl_calls(result['tool_calls'], [{'pick': {'v': [1]}}], False))
        self.assertIsNone(result['completion_tokens'])
        self.assertIsNone(result['tps'])


class ScoringTests(unittest.TestCase):
    def test_gpqa_only_completed_content_counts_in_all_metrics_and_checkpoints(self):
        arrow = Mock()
        table = {'question': Mock(), 'answer': Mock()}
        table['question'].to_pylist.return_value = ['one', 'two']
        table['answer'].to_pylist.return_value = ['A', 'A']
        arrow.parquet.read_table.return_value = table
        streams = [
            chunk('stop', reasoning='Answer: A'),
            chunk('length', content=r'\boxed{A}'),
            chunk('length', reasoning_content='Answer: A'),
            chunk('stop', content=r'\boxed{\text{A}}', reasoning='Answer: B'),
            chunk('stop', content='Answer: B', reasoning='Answer: A'),
            chunk('stop', content='<think>Answer: A</think>'),
        ]
        checkpoints = []
        with patch.dict(sys.modules, {'pyarrow': arrow, 'pyarrow.parquet': arrow.parquet}), \
                patch.object(suite, 'hf_hub_download', return_value='fixture'), \
                patch('urllib.request.urlopen', side_effect=[io.BytesIO(s + DONE) for s in streams]), \
                redirect_stdout(io.StringIO()):
            report = suite.run_gpqa('http://mock.invalid', 'model', 32, 'high', n_samples=3,
                                    checkpoint_fn=checkpoints.append)
        self.assertEqual(len(checkpoints), 1)
        for result in (report, checkpoints[0]):
            self.assertEqual(result['passed'], 1)
            self.assertEqual(result['accuracy_pct'], 16.67)
            self.assertEqual(result['per_seed_pct'], [50.0, 0.0, 0.0])
            self.assertEqual(result['pass_at_k_pct'], 50.0)
            self.assertEqual(result['truncated_runs'], 2)
            self.assertEqual(result['diagnostic_passed'], 4)
            self.assertEqual(result['diagnostic_accuracy_pct'], 66.67)
            self.assertIsNone(result['total_completion_tokens'])
            self.assertIsNone(result['avg_tps'])
            first, second = result['details']
            self.assertEqual([s['answer_source'] for s in first['samples']], ['reasoning', 'content', 'reasoning'])
            self.assertTrue(all(s['pred'] is None and s['diagnostic_ok'] for s in first['samples']))
            self.assertEqual(second['samples'][1]['diagnostic_pred'], 'B')
            self.assertEqual(second['samples'][2]['answer_source'], 'none')

    def test_gpqa_requires_a_final_choice(self):
        for text in ('Answer: A', 'The final answer is **A**.', r'\(\boxed{A}\)', 'Solution\n(A)'):
            self.assertEqual(suite.extract_gpqa_choice(text), 'A')
        for text in ('considering A', 'Answer: (A', 'Answer: A\nStill thinking',
                     '<think>\nAnswer: A', r'\boxed{\text{A}'):
            self.assertIsNone(suite.extract_gpqa_choice(text))

    def test_bfcl_types_are_checked_before_container_equality(self):
        def matches(actual, expected):
            call = {'function': {'name': 'pick', 'arguments': json.dumps({'v': actual})}}
            return suite.grade_bfcl_calls([call], [{'pick': {'v': [expected]}}], False)

        for a, b in ((True, 1), (False, 0), (False, 0.0), (1, 1.0), (10**20, 10**20 + 1)):
            self.assertFalse(matches(a, b))
            self.assertFalse(matches([{'x': [b]}], [{'x': [a]}]))
        self.assertTrue(matches({'x': [True, 1, 1.00001, 'A-b']}, {'x': [True, 1, 1.0, 'ab']}))
        self.assertFalse(matches(1.1, 1.0))

    def test_both_gsm8k_extractors_require_a_complete_fixed_point_answer(self):
        for extract in (native.extract_gsm8k_number, a2a.extract_gsm8k_number):
            for text, value in (('work\n#### -$1,234.50\n', '-1234.50'), (r'\boxed{+0012}', '+0012'),
                                ('<think>#### 13</think>#### 12', '12'), (r'\[\boxed{12}\]', '12')):
                self.assertEqual(extract(text), value)
            for value in ('12/13', '12e3', '12.0e-5', '12 / 13', '12 bananas', '1,2', '12.3.4', '1 + 12'):
                self.assertIsNone(extract('#### ' + value))
                self.assertIsNone(extract(r'\boxed{' + value + '}'))
            for text in ('12', 'First I got 12', '#### 12\nunfinished', '<think>#### 12', '#### 12\n#### 12e3'):
                self.assertIsNone(extract(text))
            self.assertEqual(extract('First I got 12', diagnostic=True), '12')

    def test_a2a_gsm8k_does_not_score_diagnostics_or_invent_missing_usage(self):
        rows = [{'question': 'q', 'answer': '#### 12'}] * 2
        streams = [io.BytesIO(chunk('stop', content='12') + DONE),
                   io.BytesIO(chunk('stop', content='#### 12') + data({'usage': USAGE}) + DONE)]
        with patch.object(a2a, 'load_gsm8k', return_value=rows), \
                patch('urllib.request.urlopen', side_effect=streams), redirect_stdout(io.StringIO()):
            result = a2a.run_gsm8k('http://mock.invalid', '', 'model', 2, 32)
        self.assertEqual(result['passed'], 1)
        self.assertIsNone(result['decode_tps'])
        self.assertIsNone(result['details'][0]['pred'])
        self.assertEqual(result['details'][0]['diagnostic_pred'], '12')

    def test_invalid_benchmarks_fail_before_model_discovery_or_output(self):
        for names in ('', ' , ', 'unknown', 'gpqa,unknown', 'bfcl,'):
            argv = ['eval_quality_suite.py', '--benchmarks', names, '--out', 'unused.json']
            with self.subTest(names=names), patch.object(sys, 'argv', argv), \
                    patch('urllib.request.urlopen') as request, patch.object(suite.Path, 'mkdir') as mkdir, \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                suite.main()
            self.assertEqual(exc.exception.code, 2)
            request.assert_not_called()
            mkdir.assert_not_called()
