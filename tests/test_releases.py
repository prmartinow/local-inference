"""Release selection and unit rollback require no running system manager."""
import importlib.util
import json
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


    def test_freeze_legacy_before_checkout_changes(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            checkout, root, original, target = (folder / n for n in ("checkout", "root", "original", "restored"))
            for path in (root, original, target):
                path.mkdir()
            for name in release.LEGACY_INPUTS:
                src = checkout / name
                src.parent.mkdir(parents=True, exist_ok=True)
                src.write_text("before fast forward")
            (checkout / "local.env").write_text("do not capture")
            name = "local-inference-memory-relay.service"
            unit = checkout / "systemd/user" / name
            unit.parent.mkdir(parents=True)
            unit.write_text(f"[Service]\nExecStart=/bin/python {checkout}/src/local_inference/memory_relay.py\n"
                            f"WorkingDirectory={checkout}\nEnvironmentFile={folder}/host.env\n"
                            f"# This checkout prefix is unrelated: {checkout}-extra\n")
            records = {name: {"symlink": str(unit)}, "local-inference.service": "file",
                       "local-inference.service.d/99-versioned-release.conf": "missing"}
            (original / "units.json").write_text(json.dumps(records))
            (original / "local-inference.service").write_text("[Service]\nWorkingDirectory=" + str(checkout))
            frozen = release.freeze_legacy(root, original, checkout)
            self.assertEqual(frozen.stat().st_mode & 0o777, 0o700)
            self.assertTrue((original / "units.json").is_file())
            self.assertFalse((frozen / "runtime/local.env").exists())
            replacement = checkout / "src/local_inference/memory_relay.py"
            replacement.write_text("changed at fast forward")
            unit.unlink()
            release.restore(frozen, target)
            self.assertFalse((target / name).is_symlink())
            text = (target / name).read_text()
            previous = frozen / "runtime/src/local_inference/memory_relay.py"
            self.assertIn(str(previous), text)
            self.assertEqual(previous.read_text(), "before fast forward")
            self.assertIn(str(checkout) + "-extra", text)
            self.assertIn(f"EnvironmentFile={folder}/host.env", text)
            self.assertIn(str(frozen / "runtime"), (target / "local-inference.service").read_text())
            previous.chmod(0o600)
            previous.write_text("incorrect")
            (target / name).write_text("existing")
            with self.assertRaisesRegex(ValueError, "artifact has changed"):
                release.restore(frozen, target)
            self.assertEqual((target / name).read_text(), "existing")

    def test_freeze_rejects_external_symlink(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for name in release.LEGACY_INPUTS:
                path = folder / "checkout" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            unexpected = folder / "external"
            unexpected.write_text("external content")
            (folder / "units.json").write_text(json.dumps({"local-inference.service": {"symlink": str(unexpected)}}))
            with self.assertRaisesRegex(ValueError, "Unrecognized legacy symlink"):
                release.freeze_legacy(folder, folder, folder / "checkout")
            self.assertEqual(list((folder / "unit-backups").iterdir()), [])
