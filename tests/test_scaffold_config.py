"""Exercise harness writes only inside a temporary home."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import scaffold


class HarnessConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        home = patch.object(Path, "home", return_value=self.root)
        home.start()
        self.addCleanup(home.stop)
        self.hermes = self.root / ".hermes/config.yaml"
        self.hermes.parent.mkdir()

    def configure(self, tool, ctx=4096):
        scaffold.write_harness_config(self.root, tool, "http://localhost/v1", ctx)

    def test_invalid_json_never_replaced(self):
        for tool, name, data in (
            ("opencode", "opencode.json", b'{"keep":'),
            ("opencode", "opencode.json", b'{"keep":1,"keep":2}'),
            ("opencode", "opencode.json", b'{"provider":{"other":{},"other":{}}}'),
            ("opencode", "opencode.json", b'{"provider":[]}'),
            ("opencode", "opencode.json", b'{"provider":{"qwen4_fast":{"options":false}}}'),
            ("pi", ".pi/agent/models.json", b'[]'),
            ("pi", ".pi/agent/models.json", b'{"x":NaN}'),
            ("pi", ".pi/agent/models.json", b'{"x":1e9999}'),
            ("claude", ".claude/settings.local.json", b'\xff'),
            ("happy", ".claude/settings.local.json", b'{"env":false}'),
        ):
            with self.subTest(tool=tool, data=data):
                path = self.root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                with self.assertRaisesRegex(ValueError, path.name):
                    self.configure(tool)
                self.assertEqual(path.read_bytes(), data)
                self.assertFalse(list(path.parent.glob(path.name + ".bak*")))

    def test_claude_checks_both_files_before_writing(self):
        user = self.root / ".claude.json"
        user.write_text("null")
        local = self.root / ".claude/settings.local.json"
        local.parent.mkdir()
        local.write_text('{"env":{"keep":"yes"}}')
        with self.assertRaisesRegex(ValueError, user.name):
            self.configure("claude")
        self.assertEqual(user.read_text(), "null")
        self.assertEqual(local.read_text(), '{"env":{"keep":"yes"}}')
        self.assertFalse(list(self.root.rglob("*.bak*")))

    def test_claude_respects_explicit_onboarding_setting(self):
        user = self.root / ".claude.json"
        user.write_text('{"hasCompletedOnboarding":false}')
        self.configure("claude")
        self.assertEqual(user.read_text(), '{"hasCompletedOnboarding":false}')
        self.assertFalse((self.root / ".claude.json.bak").exists())

    def test_backup_error_prevents_replace(self):
        path = self.root / "opencode.json"
        path.write_text("{}")
        with patch.object(scaffold.os, "link", side_effect=PermissionError), self.assertRaises(PermissionError):
            self.configure("opencode")
        self.assertEqual(path.read_bytes(), b"{}")
        self.assertEqual(set(self.root.iterdir()), {path, self.hermes.parent})

    def test_opencode_merges_nested_options_and_keeps_each_backup(self):
        path = self.root / "opencode.json"
        before = json.dumps({"provider": {"other": {}, "qwen4_fast": {
            "options": {"timeout": 3}, "models": {scaffold.MODEL_ID: {"limit": {"extra": 7}}}}}})
        path.write_text(before)
        self.configure("opencode")
        first = path.read_bytes()
        self.configure("opencode", 8192)
        self.configure("opencode", 8192)
        providers = json.loads(path.read_bytes())["provider"]
        self.assertIn("other", providers)
        self.assertEqual(providers["qwen4_fast"]["options"]["timeout"], 3)
        limit = providers["qwen4_fast"]["models"][scaffold.MODEL_ID]["limit"]
        self.assertEqual((limit["context"], limit["extra"]), (8192, 7))
        self.assertEqual((self.root / "opencode.json.bak").read_text(), before)
        self.assertEqual((self.root / "opencode.json.bak.1").read_bytes(), first)
        self.assertEqual(len(list(self.root.glob("*.bak*"))), 2)

    def test_pi_merges_only_matching_model(self):
        path = self.root / ".pi/agent/models.json"
        path.parent.mkdir(parents=True)
        models = [{"id": "unrelated"}, {"id": scaffold.MODEL_ID, "custom": True, "cost": {"extra": 7}}]
        path.write_text(json.dumps({"providers": {"qwen4_fast": {"models": models}}}))
        self.configure("pi")
        self.configure("pi")
        result = json.loads(path.read_bytes())["providers"]["qwen4_fast"]["models"]
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0], models[0])
        self.assertTrue(result[1]["custom"])
        self.assertEqual(result[1]["cost"]["extra"], 7)
        self.assertEqual(result[1]["contextWindow"], 4096)

    def test_pi_refuses_ambiguous_models(self):
        path = self.root / ".pi/agent/models.json"
        path.parent.mkdir(parents=True)
        for models in ({}, [None], [{"id": scaffold.MODEL_ID}] * 2):
            with self.subTest(models=models):
                before = json.dumps({"providers": {"qwen4_fast": {"models": models}}})
                path.write_text(before)
                with self.assertRaisesRegex(ValueError, path.name):
                    self.configure("pi")
                self.assertEqual(path.read_text(), before)
                self.assertFalse(list(path.parent.glob("*.bak*")))

    def test_hermes_scalar_and_inline_comment_are_updated_once(self):
        self.hermes.write_text('model: "vendor/old #1"  # selected\ngateway: true\n')
        self.configure("hermes")
        first = self.hermes.read_text()
        self.configure("hermes")
        self.assertEqual(self.hermes.read_text(), first)
        self.assertEqual(first.count("model:"), 1)
        self.assertIn("model:  # selected\n  default: " + scaffold.MODEL_ID, first)
        self.assertTrue(first.endswith("gateway: true\n"))

    def test_hermes_keeps_unknown_children_comments_and_nested_model(self):
        before = ("# keep\nmodel: # active\n    default: old # note\n\n# comment\n"
                  "    extra:\n      provider: private\n    provider: old\n"
                  "    timeout: 10\n    prompt: |\n      # literal\ngateway:\n  model: nested\n")
        self.hermes.write_text(before)
        self.configure("hermes")
        result = self.hermes.read_text()
        self.assertIn("model: # active\n    default: " + scaffold.MODEL_ID + " # note", result)
        self.assertIn("\n\n# comment\n    extra:\n      provider: private\n    provider: custom\n", result)
        self.assertIn("    timeout: 10\n    prompt: |\n      # literal\n", result)
        self.assertIn("    base_url: http://localhost/v1\n", result)
        self.assertTrue(result.endswith("gateway:\n  model: nested\n"))

    def test_hermes_preserves_indented_lists_and_following_comments(self):
        before = "  fallback:\n  - name: other\n  model: old\n\n  # gateway\n  gateway: yes\n"
        self.hermes.write_text(before)
        self.configure("hermes")
        result = self.hermes.read_text()
        self.assertTrue(result.startswith("  fallback:\n  - name: other\n  model:\n    default: "))
        self.assertTrue(result.endswith("\n\n  # gateway\n  gateway: yes\n"))
        self.assertEqual(result.count("model:"), 1)

    def test_hermes_refuses_ambiguous_or_unsupported_model(self):
        for text in ("model: one\nmodel: two\n", "model: {default: old, keep: yes}\n",
                     "model:\n  default: one\n  default: two\n", "model: [broken\n",
                     "model:\n  provider:\n    nested: yes\n", "model: |\n  old\n",
                     "model:\n  provider: old\n  'provider': other\n", "model: *alias\n"):
            with self.subTest(text=text):
                self.hermes.write_text(text)
                with self.assertRaisesRegex(ValueError, "config.yaml"):
                    self.configure("hermes")
                self.assertEqual(self.hermes.read_text(), text)
                self.assertFalse(list(self.hermes.parent.glob("*.bak*")))
