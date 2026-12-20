"""Offline regression checks for numeric answers and parallel tool calls."""
import itertools
import sys
import unittest
from unittest.mock import Mock, patch

from tools import eval_accuracy, eval_accuracy_a2a

# The grader itself needs no dataset downloads or Hub client.
with patch.dict(sys.modules, huggingface_hub=Mock()):
    from tools.eval_quality_suite import grade_bfcl_calls


def call(value):
    return {'function': {'name': 'pick', 'arguments': {'v': value}}}


class GradingTests(unittest.TestCase):
    def test_equivalent_decimal_spellings(self):
        for module in (eval_accuracy, eval_accuracy_a2a):
            self.assertIsNone(module.norm_num(None))
            self.assertEqual(module.norm_num('+0010.000'), '10')
            self.assertEqual(module.norm_num('-0.000'), '0')
            self.assertEqual(module.norm_num(' -0010.0300 '), '-10.03')
            self.assertEqual(module.norm_num(' 1000 '), '1000')

    def test_distinct_answers_survive_extraction_and_grading(self):
        for module in (eval_accuracy, eval_accuracy_a2a):
            def answer(text):
                return module.norm_num(module.extract_gsm8k_number('#### ' + text))
            for left, right in [('1.234567', '1.234568'), ('2.0000001', '2'),
                                ('9,007,199,254,740,993', '9007199254740992'),
                                ('0.' + '0' * 32 + '1', '0')]:
                with self.subTest(module=module.__name__, left=left):
                    self.assertNotEqual(answer(left), answer(right))

    def test_parallel_matching_reassigns_an_ambiguous_call(self):
        reference = [{'pick': {'v': [1, 2]}}, {'pick': {'v': [1]}}]
        for pair in ([1, 2], [2, 1]):
            self.assertTrue(grade_bfcl_calls(list(map(call, pair)), reference, False))
        self.assertFalse(grade_bfcl_calls([call(2), call(2)], reference, False))
        self.assertFalse(grade_bfcl_calls([call(1)], reference, False))
        self.assertTrue(grade_bfcl_calls([call(1), call(1)], reference, False))

    def test_matching_handles_chained_reassignments(self):
        reference = [{'pick': {'v': values}} for values in ([1, 2], [2, 3], [1])]
        for order in itertools.permutations([call(1), call(2), call(3)]):
            self.assertTrue(grade_bfcl_calls(list(order), reference, False))
        self.assertFalse(grade_bfcl_calls([call(1), call(3), call(3)], reference, False))

    def test_irrelevance_and_argument_validation(self):
        self.assertTrue(grade_bfcl_calls([], None, True))
        self.assertFalse(grade_bfcl_calls([call(1)], None, True))
        reference = [{'pick': {'v': [1]}}]
        for bad in ('{', '[]', '{"v": 1, "other": 2}'):
            self.assertFalse(grade_bfcl_calls([{'function': {'name': 'pick', 'arguments': bad}}], reference, False))
