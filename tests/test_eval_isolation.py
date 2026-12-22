"""Offline grading checks using local fixtures only."""
import base64
import json
import os
import pickle
import shutil
import socket
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

from tools import eval_quality_suite as suite, bench_long_tasks_a2a as long_tasks
from tools.eval_sandbox import check_humaneval_solution, norm_num, run_python


class GradingTests(unittest.TestCase):
    def test_decimal_comparison(self):
        self.assertEqual(norm_num('+0010.000'), '10')
        self.assertEqual(norm_num('-0.000'), '0')
        self.assertNotEqual(norm_num('1.234567'), norm_num('1.234568'))
        self.assertNotEqual(norm_num('2.0000001'), norm_num('2'))

    def test_parallel_matching_reassigns_an_ambiguous_call(self):
        def call(x):
            return {'function': {'name': 'pick', 'arguments': {'v': x}}}
        reference = [{'pick': {'v': [1, 2]}}, {'pick': {'v': [1]}}]
        for pair in ([1, 2], [2, 1]):
            self.assertTrue(suite.grade_bfcl_calls(list(map(call, pair)), reference, False))
        self.assertFalse(suite.grade_bfcl_calls([call(2), call(2)], reference, False))

    def test_only_json_and_pickled_string_literals_are_accepted(self):
        tests = [{'input': '1', 'output': '2'}]
        def pack(blob):
            return base64.b64encode(zlib.compress(blob)).decode()
        self.assertEqual(suite.decode_lcb_tests(json.dumps(tests)), tests)
        self.assertEqual(suite.decode_lcb_tests(pack(pickle.dumps(json.dumps(tests)))), tests)
        for blob in (pickle.dumps(str), pickle.dumps('[]') + b'x', pickle.dumps(tests)):
            with self.assertRaises(ValueError):
                suite.decode_lcb_tests(pack(blob))

    def test_generated_project_rejects_absolute_and_traversing_paths(self):
        paths = ('/absolute.py', '../escape.py', 'C:/escape.py', 'sub\\..\\escape.py', '.')
        submission = '\n'.join(f'=== FILE: {name} ===\n```python\nraise Exception()\n```' for name in paths)
        with patch.object(long_tasks.sys, 'platform', 'linux'):
            result = long_tasks.extract_and_verify_project(submission, 'path_test')
        self.assertEqual(result['files_extracted'], 0)

    def test_missing_sandbox_never_falls_back_to_host(self):
        with patch('tools.eval_sandbox.shutil.which', return_value=None), self.assertRaises(RuntimeError):
            run_python('pass')


@unittest.skipUnless(shutil.which('bwrap') and Path('/usr/bin/python3').exists(), 'Linux bubblewrap required')
class SandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            run_python('pass')
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_network_and_process_creation_are_isolated(self):
        with socket.socket() as host_socket:
            host_socket.bind(('127.0.0.1', 0))
            host_socket.listen()
            code = f'''import os, socket
s = socket.socket()
s.settimeout(1)
assert s.connect_ex(('127.0.0.1', {host_socket.getsockname()[1]})) != 0
try:
    pid = os.fork()
except OSError:
    print('isolated')
else:
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    raise AssertionError('fork unexpectedly allowed')
'''
            self.assertEqual(run_python(code), (0, 'isolated\n'))

    def test_private_files_and_environment_not_visible(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'LOCAL_TEST_SENTINEL': 'private'}):
            code = f'import os; assert not os.path.exists({folder!r}); assert "LOCAL_TEST_SENTINEL" not in os.environ; print(42)'
            self.assertEqual(run_python(code), (0, '42\n'))

    def test_humaneval_requires_completed_checks_and_prefers_python(self):
        def grade(text):
            return check_humaneval_solution('def f(x):\n    """Increment."""\n', text,
                                            'def check(f): assert f(1) == 2', 'f')[0]
        self.assertTrue(grade('```\nillustration\n```\n```python\ndef f(x): return x+1\n```'))
        self.assertFalse(grade('    return x'))
        self.assertFalse(grade('    raise SystemExit(0)'))

    def test_stdin_and_function_grading(self):
        tests = [{'input': '3', 'output': '4'}]
        self.assertTrue(suite.grade_lcb_problem('print(int(input())+1)', tests, '', {})[0])
        code = 'class Solution:\n    def inc(self, x): return x+1\nif __name__ == "__main__": raise Exception()'
        self.assertTrue(suite.grade_lcb_problem(code, tests, 'class Solution:', {'func_name': 'inc'})[0])
        self.assertFalse(suite.grade_lcb_problem('raise SystemExit(0)', tests, 'class Solution:', {'func_name': 'inc'})[0])
