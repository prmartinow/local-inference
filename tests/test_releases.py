"""Release selection and unit rollback require no running system manager."""
import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

script = Path(__file__).resolve().parents[1] / "scripts/release.py"
spec = importlib.util.spec_from_file_location("release", script)
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseTest(unittest.TestCase):
    def test_stage_select_restore(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            repo, root, units = (folder / n for n in ("repo", "root", "units"))
            for path in (repo, root, units):
                path.mkdir()
            def git(*args):
                subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True)
            git("init", "-q")
            for name in release.MANAGED:
                p = repo / "systemd/user" / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("test one")
            def commit():
                git("add", "systemd")
                git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "test")
                return release.stage(root, repo, "HEAD")
            old = commit()
            (repo / "private.env").write_text("never archive untracked files")
            unit = Path("systemd/user") / release.MANAGED[0]
            (repo / unit).write_text("test two")
            new = commit()
            self.assertFalse((root / "releases" / new / "private.env").exists())
            release.select(root, old)
            name = units / release.MANAGED[0]
            name.write_text("preexisting")
            release.install(root, units)
            self.assertEqual(name.read_text(), "test one")
            release.select(root, new)
            self.assertEqual(name.read_text(), "test two")
            release.select(root, new)
            self.assertEqual((root / "previous/RELEASE").read_text().strip(), old)
            release.select(root, old)
            self.assertEqual(name.read_text(), "test one")
            release.restore(next((root / "unit-backups").iterdir()), units)
            self.assertFalse(name.is_symlink())
            self.assertEqual(name.read_text(), "preexisting")
            self.assertFalse((units / "nemotron-llama.service").exists())
