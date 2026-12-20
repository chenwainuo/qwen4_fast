"""Check the actual request body without starting a model."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from tools import bench_a2a_strata as bench


class BudgetTest(unittest.TestCase):
    def test_warmup_and_measured_limits(self):
        for budget in (None, 0, 2048):
            sent = []

            def respond(request, **kwargs):
                sent.append(json.loads(request.data))
                return io.BytesIO(b'data: {"usage":{"completion_tokens":2,"prompt_tokens":10}}\n\ndata: [DONE]\n')

            with tempfile.TemporaryDirectory() as tmp:
                args = ['bench', '--url', 'http://localhost', '--model', 'test', '--label', 'test',
                        '--out', tmp + '/result.json', '--thinking', '--categories', 'long_16k',
                        '--server-max-tokens']
                if budget is not None:
                    args.extend(['--thinking-budget', str(budget)])
                with patch.object(sys, 'argv', args), patch.object(bench.urllib.request, 'urlopen', respond), \
                        patch.object(bench, 'query_gpu_mem_mib', return_value=0), redirect_stdout(io.StringIO()):
                    bench.main()
            self.assertEqual([r.get('max_tokens') for r in sent], [32, None, None])
            for request in sent:
                self.assertEqual(request.get('thinking_budget'), budget)
                self.assertEqual('thinking_budget' in request, budget is not None)
            for request in sent[1:]:
                self.assertNotIn('max_tokens', request)
