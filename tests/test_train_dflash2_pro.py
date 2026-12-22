"""CPU-only trainer regressions. Run python3 -B -S -m unittest discover -s tests -p test_train_dflash2_pro.py"""
import argparse
import ast
import io
import math
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import MagicMock, Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / "tools" / "train_dflash2_pro.py"


def run_trainer(*options, gradients=()):
    # Execute the CLI, validation and accumulation loops without importing any ML packages.
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    tree.body = [n for n in tree.body if isinstance(n, ast.Assign)
                 or (isinstance(n, ast.ImportFrom) and n.module == "__future__")
                 or (isinstance(n, ast.FunctionDef) and n.name in ("main", "verify_vs_cuda"))]
    torch, np, model = Mock(), Mock(), Mock()
    torch.no_grad.return_value = lambda fn: fn
    np.random.default_rng.return_value.permutation.side_effect = lambda indices: indices
    np.mean.return_value = 1.0
    ds = MagicMock(total_toks=32)
    ds.__len__.return_value = len(gradients) + 1  # one held-out sequence
    ds.lens.max.return_value = 32
    ds.get_seq.side_effect = lambda idx: (idx, None, None, 0)

    events = []
    grad = Mock(value=0.0)
    model.parameters.return_value = [Mock(grad=grad), Mock(grad=None, requires_grad=False)]
    optimizer = torch.optim.AdamW.return_value
    optimizer.param_groups = [{}, {}]
    optimizer.zero_grad.side_effect = lambda **kw: setattr(grad, "value", 0.0)
    optimizer.step.side_effect = lambda: events.append(("step", grad.value))
    torch.nn.utils.clip_grad_norm_.side_effect = lambda *_: events.append(("clip", grad.value))

    def scale(factor):
        events.append(("scale", factor))
        grad.value *= factor

    grad.mul_.side_effect = scale

    def compute(model, idx, *args, train_mode, **kwargs):
        if train_mode and gradients[idx] is None:
            return None, {}
        loss = MagicMock()

        def divide(count):
            def backward():
                grad.value += gradients[idx] / count
            return Mock(backward=backward)

        loss.__truediv__.side_effect = divide
        return loss, dict.fromkeys(("loss", "kl", "ce", "sel_loss", "top1", "top16", "sel_top1",
                                    "sim_accept", "sim_tree_accept", "n_comp_blks"), 1.0)

    metrics = Mock(side_effect=compute)
    scope = dict(argparse=argparse, math=math, time=time, print=Mock(), torch=torch, np=np,
                 Path=Mock(return_value=Mock(exists=lambda: False)), load_q4b_bf16_tensors=MagicMock(),
                 DFlash2DraftModel=lambda: Mock(to=lambda device: model), DFlashDumpDataset=lambda *_: ds,
                 build_rope_cache=lambda *_: (None, None), compute_seq_loss_and_metrics=metrics)
    exec(compile(tree, str(SOURCE), "exec"), scope)
    argv = [SOURCE.name, "--train-prefix", "unused", "--out-dir", "unused", "--epochs", "1", *options]
    with patch.object(sys, "argv", argv):
        scope["main"]()
    return [call.kwargs for call in metrics.call_args_list], events


class TrainerTests(unittest.TestCase):
    def test_greedy_defaults_and_explicit_iq_sampling(self):
        for flags, temp in [((), 1.25), (("--tree-iq-sampled",), 1.60)]:
            calls, _ = run_trainer("--eval-only", *flags)
            self.assertEqual(calls, [dict(train_mode=False, tree_temp=temp, tree_decay=0.95, tree_max_width=4,
                                          kl_weight=0.75, sel_weight=1.0, kl_temp=1.0, max_window=1536,
                                          use_teacher_top1=False)])

    def test_options_reach_verify_baseline_training_and_final_validation(self):
        options = ("--tree-temp", "1.8", "--tree-decay", "0.8", "--tree-max-width", "2", "--max-window", "512",
                   "--kl-weight", "0.3", "--sel-weight", "0.4", "--kl-temp", "2", "--use-teacher-top1")
        expected = dict(train_mode=False, tree_temp=1.8, tree_decay=0.8, tree_max_width=2, max_window=512,
                        kl_weight=0.3, sel_weight=0.4, kl_temp=2.0, use_teacher_top1=True)
        self.assertEqual(run_trainer(*options, "--eval-only")[0], [expected])
        calls, _ = run_trainer(*options, gradients=[1])
        self.assertEqual(calls, [expected, dict(expected, train_mode=True), expected])

    def test_tree_growth_uses_temperature_decay_and_width(self):
        # Run the actual per-block simulation with token 0 two logits ahead at every depth.
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        loop, = (n for n in ast.walk(tree) if isinstance(n, ast.For) and getattr(n.target, "id", None) == "bi")
        block = compile(ast.Module(body=[loop], type_ignores=[]), str(SOURCE), "exec")

        class Token(int):
            def item(self):
                return int(self)

        def softmax(gap, dim):
            top = math.exp(gap)
            return Mock(tolist=lambda: [top / (top + 15)] + [1 / (top + 15)] * 15)

        logits = MagicMock()
        logits.__add__.return_value = logits  # zero pair scores
        logits.argmax.return_value = 0
        logits.__truediv__.side_effect = lambda temp: 2 / temp
        rows = {(0, s): 0 for s in range(7)}
        ids = {(0, s, k): Token(k) for s in range(7) for k in range(16)}
        fixture = dict(cb=1, comp_b=[True], anc_b=[Token(0)], SEL_TOPK=16, F=Mock(softmax=softmax),
                       model=Mock(sel_pred_cb=[1] * 16, sel_succ_cb=[MagicMock()]), hp_b=rows,
                       real_cids_b={**rows, **ids}, real_cu_b=dict.fromkeys(rows, logits),
                       t_top1_b={**rows, 0: Mock(tolist=lambda: [0] * 7)},
                       sim_lin_acc_sum=0, sim_lin_blks=0, sim_tree_acc_sum=0)
        for temp, decay, width, expected in [(1.25, 0.95, 4, 4), (1.60, 0.95, 4, 3), (1.25, 0.4, 4, 3),
                                             (1.25, 0.95, 2, 5), (1.25, 0.95, 1, 8)]:
            scope = dict(fixture, tree_temp=temp, tree_decay=decay, tree_max_width=width)
            exec(block, scope)
            self.assertEqual((scope["sim_lin_blks"], scope["sim_lin_acc_sum"], scope["sim_tree_acc_sum"]),
                             (1, 8, expected), (temp, decay, width))

    def test_invalid_options(self):
        for flags in [("--tree-temp", "nan"), ("--tree-temp", "0"), ("--tree-decay", "1.1"),
                      ("--tree-max-width", "0"), ("--tree-max-width", "17"), ("--grad-accum", "0"),
                      ("--tree-temp", "1.4", "--tree-iq-sampled")]:
            with self.subTest(flags=flags), patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as exc:
                run_trainer(*flags)
            self.assertEqual(exc.exception.code, 2)

    def test_only_partial_step_rescaled_before_clipping(self):
        _, events = run_trainer("--grad-accum", "4", gradients=[1, 3, 5, 7, 6, None, 8])
        self.assertEqual(events, [("clip", 4), ("step", 4), ("scale", 2), ("clip", 7), ("step", 7)])

    def test_no_extra_step_for_exact_or_empty_group(self):
        for gradients, events in [([2, 4], [("clip", 3), ("step", 3)]), ([None], []), ([], [])]:
            self.assertEqual(run_trainer("--grad-accum", "2", gradients=gradients)[1], events)
