"""A benchmark must not count a broken stream as completed work."""
import io
import json
import unittest
from unittest.mock import patch

from tools import bench_a2a_strata as strata, bench_long_tasks_a2a as long_tasks
from tools import bench_standard_v1_a2a as standard


class BenchmarkStreams(unittest.TestCase):
    def setUp(self):
        for module, name in ((strata, 'query_gpu_mem_mib'), (long_tasks, 'get_gpu_mem_mib'),
                             (standard, 'query_gpu_mem_mib')):
            probe = patch.object(module, name, return_value=None)
            probe.start()
            self.addCleanup(probe.stop)

    def run_client(self, module, chunks):
        wire = ''.join('data: ' + (json.dumps(c) if isinstance(c, dict) else c) + '\n\n' for c in chunks)
        args = ('http://example.invalid', '', 'mock')
        with patch('urllib.request.urlopen', return_value=io.BytesIO(wire.encode())):
            if module is strata:
                return strata.run_one_request(*args, 'hello', 12, 0.0, 1.0, 20, 42, False, 'off')
            if module is long_tasks:
                return long_tasks.stream_chat_trace(*args, 'hello', 12)
            return standard.run_spec(*args, dict(id='test', case_id='short', phase='performance',
                                                  messages=[], max_output_tokens=12, seed=42))

    delta = {'choices': [{'delta': {'content': 'answer'}}]}
    final = {'choices': [{'delta': {}, 'finish_reason': 'stop'}]}
    usage = {'choices': [], 'usage': {'prompt_tokens': 3, 'completion_tokens': 2}}

    def test_complete_and_usage_only_final_chunk(self):
        for module in (strata, long_tasks, standard):
            with self.subTest(module=module.__name__):
                rec = self.run_client(module, [self.delta, self.final, self.usage, '[DONE]'])
                self.assertEqual(rec['finish_reason'], 'stop')
                self.assertEqual(rec.get('usage', rec)['completion_tokens'], 2)

    def test_premature_end_or_error_never_counts_as_completion(self):
        for chunks in ([self.delta], [self.delta, self.final], [self.delta, '[DONE]'],
                       [self.delta, {'error': {'message': 'failed'}}, self.final, '[DONE]'],
                       [self.delta, 'invalid', self.final, '[DONE]']):
            for module in (strata, long_tasks, standard):
                with self.subTest(module=module.__name__, chunks=chunks):
                    if module is standard:
                        self.assertEqual(self.run_client(module, chunks)['status'], 'failed')
                    else:
                        with self.assertRaises((RuntimeError, ValueError)):
                            self.run_client(module, chunks)

    def test_missing_usage_does_not_report_zero_throughput(self):
        for module in (strata, long_tasks, standard):
            with self.subTest(module=module.__name__):
                if module is standard:
                    self.assertEqual(self.run_client(module, [self.delta, self.final, '[DONE]'])['status'], 'failed')
                else:
                    with self.assertRaisesRegex(ValueError, 'usage'):
                        self.run_client(module, [self.delta, self.final, '[DONE]'])

    def test_long_tasks_grade_only_the_visible_answer(self):
        reasoning = {'choices': [{'delta': {'reasoning_content': 'discarded draft'}}]}
        rec = self.run_client(long_tasks, [reasoning, self.delta, self.final, self.usage, '[DONE]'])
        self.assertEqual(rec['_full_text'], 'answer')
