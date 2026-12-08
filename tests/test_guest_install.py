import os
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


if __name__ == "__main__":
    unittest.main()
