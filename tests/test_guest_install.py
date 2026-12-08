import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASE = """services:
  model-client:
    image: test
    volumes:
      - ./model_client.py:/service/model_client.py:ro
      - /local/tls:/tls:ro
  hindsight:
    image: test-memory
"""


class GuestInstallationTests(unittest.TestCase):
    def test_scoped_compose_change_activation_rejection_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            platform = Path(tmp)
            agents = platform / "agents"
            agents.mkdir()
            compose = agents / "compose.yaml"
            compose.write_text(BASE)
            wrapper = platform / "compose.sh"
            wrapper.write_text("#!/bin/sh\n"
                               "if [ -e \"$FAIL_CONFIG\" ] && [ \"$2\" = config ]; then exit 4; fi\n"
                               "echo \"$@\" >> \"$COMPOSE_CALLS\"\n")
            wrapper.chmod(0o755)
            failed = platform / "fail"
            calls = platform / "calls"
            env = dict(os.environ, FAIL_CONFIG=str(failed), COMPOSE_CALLS=str(calls))
            def install(action, *args, check=True):
                return subprocess.run([sys.executable, ROOT / "scripts/install-guest-adapter.py", action,
                                       "--agents", agents, *args], env=env, capture_output=True, check=check)

            install("stage")
            self.assertEqual(compose.read_text(), BASE)
            failed.touch()
            result = install("activate", "--upstream", "https://127.0.0.1:1234", check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(compose.read_text(), BASE)
            failed.unlink()
            install("activate", "--upstream", "https://127.0.0.1:1234")
            self.assertIn("LOCAL_INFERENCE_GUEST_UPSTREAM", compose.read_text())
            self.assertIn("/service/probe-memory-inference.py:ro", compose.read_text())
            self.assertTrue(all("model-client" in line for line in calls.read_text().splitlines() if " up " in line))
            compose.write_text(compose.read_text() + "  unrelated:\n    image: preserve\n")
            install("rollback")
            self.assertEqual(compose.read_text(), BASE + "  unrelated:\n    image: preserve\n")

    def test_hindsight_mount_changes_preserve_commands_secrets_and_rollback(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            agents = folder / "agents"
            agents.mkdir()
            source = BASE + """    entrypoint: ["/app/api/.venv/bin/python", "/service/hindsight_start.py"]
    command: ["existing-service", "argument"]
    environment:
      EXAMPLE_PRIVATE: private-sentinel
    volumes:
      - ./hindsight_start.py:/service/hindsight_start.py:ro
      - /local/secrets:/run/baomu-llm:ro
"""
            compose = agents / "compose.yaml"
            compose.write_text(source)
            wrapper = folder / "compose.sh"
            wrapper.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" >> \"$CALLS\"\n"
                               "if [ \"$2\" = exec ] && [ -f \"$FAIL\" ]; then exit 1; fi\n")
            wrapper.chmod(0o755)
            failed = folder / "fail"
            calls = folder / "calls"
            env = dict(os.environ, FAIL=str(failed), CALLS=str(calls))
            def install(action):
                return subprocess.run([sys.executable, ROOT / "scripts/install-guest-adapter.py", action,
                                       "--agents", agents, "--service", "hindsight"], env=env, capture_output=True)

            failed.touch()
            self.assertNotEqual(install("activate").returncode, 0)
            self.assertEqual(source, compose.read_text())
            self.assertNotIn("up", calls.read_text().splitlines())
            failed.unlink()
            self.assertEqual(install("activate").returncode, 0)
            text = compose.read_text()
            self.assertIn('    entrypoint: ["/app/api/.venv/bin/python", "/service/hindsight_start.py"]', text)
            self.assertIn('    command: ["existing-service", "argument"]', text)
            self.assertIn("/service/check-memory-space.py:ro", text)
            self.assertIn("/local/secrets:/run/baomu-llm:ro", text)
            self.assertNotIn("private-sentinel", (agents / ".local-inference-hindsight/activation.json").read_text())
            self.assertEqual(install("rollback").returncode, 0)
            self.assertEqual(source, compose.read_text())

    def test_hindsight_hook_preserves_argv_and_environment_only_after_preflight(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            entry = folder / "hindsight_start.py"
            shutil.copyfile(ROOT / "scripts/hindsight-space-entrypoint.py", entry)
            result = folder / "result"
            env = dict(os.environ, RESULT=str(result), AUTH_SENTINEL="inherited")
            helper = folder / "check-memory-space.py"
            original = folder / "original_hindsight_start.py"
            original.write_text("import json, os, sys\nfrom pathlib import Path\n"
                                "Path(os.environ['RESULT']).write_text(json.dumps([sys.argv[1:], os.environ['AUTH_SENTINEL']]))")
            command = [sys.executable, entry, "app", "two words"]
            helper.write_text("raise SystemExit(4)")
            self.assertEqual(subprocess.run(command, env=env).returncode, 4)
            self.assertFalse(result.exists())
            helper.write_text("raise SystemExit(0)")
            subprocess.run(command, env=env, check=True)
            self.assertEqual(json.loads(result.read_text()), [["app", "two words"], "inherited"])


if __name__ == "__main__":
    unittest.main()
