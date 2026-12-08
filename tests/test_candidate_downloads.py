import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "download_candidate_models.sh"


class CandidateDownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root / "selection.tsv"
        bin_dir = self.root / "hf-venv" / "bin"
        bin_dir.mkdir(parents=True)
        for name, body in {
            "python": "exit 0",
            "hf": 'echo "$2" >> "$CALLS"\n[[ "$2" != fail/* ]]',
        }.items():
            path = bin_dir / name
            path.write_text("#!/usr/bin/env bash\n" + body + "\n")
            path.chmod(0o755)
        self.calls = self.root / "calls"
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.root),
            "LOCAL_INFERENCE_DATA_ROOT": "data",
            "LOCAL_INFERENCE_HF_VENV": str(bin_dir.parent),
            "LOCAL_INFERENCE_CANDIDATE_MODEL_MANIFEST": str(self.manifest),
            "CALLS": str(self.calls),
        }

    def run_script(self):
        return subprocess.run(
            ["bash", str(SCRIPT)], cwd=self.root, env=self.env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=15,
        )

    def test_missing_or_empty_override_never_populates_the_manifest(self):
        for exists in (False, True):
            with self.subTest(exists=exists):
                if exists:
                    self.manifest.touch()
                result = self.run_script()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.calls.exists())
                self.assertEqual(self.manifest.exists(), exists)
                if exists:
                    self.assertEqual(self.manifest.read_bytes(), b"")

    def test_every_finished_download_contributes_its_exit_status(self):
        # Keep the manifest reader busy until the stub downloads have exited.
        self.manifest.write_text("ok/a\nfail/b\nfail/c\n" + "# padding\n" * 30000)
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("failures=2", result.stdout)
        self.assertCountEqual(self.calls.read_text().splitlines(), ["ok/a", "fail/b", "fail/c"])

    def test_default_reads_repository_manifest_from_another_working_directory(self):
        del self.env["LOCAL_INFERENCE_CANDIDATE_MODEL_MANIFEST"]
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout)
        manifest = ROOT / "config" / "candidate-models.tsv"
        expected = [
            line.split("\t")[0] for line in manifest.read_text().splitlines()
            if line and not line.startswith("#")
        ]
        self.assertCountEqual(self.calls.read_text().splitlines(), expected)
        self.assertFalse((self.root / "data/model-download-manifests/candidate-models.tsv").exists())
        self.assertTrue((self.root / "data/logs/candidate-model-downloads/latest.log").is_file())

    def test_existing_data_root_selection_is_honored_without_an_override(self):
        del self.env["LOCAL_INFERENCE_CANDIDATE_MODEL_MANIFEST"]
        legacy = self.root / "data/model-download-manifests/candidate-models.tsv"
        legacy.parent.mkdir(parents=True)
        legacy.write_text("ok/custom")  # Last row has no newline.
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.calls.read_text().splitlines(), ["ok/custom"])

    def test_invalid_parallelism_fails_before_downloads(self):
        self.manifest.write_text("ok/a\n")
        for value in ("0", "several"):
            with self.subTest(value=value):
                self.env["LOCAL_INFERENCE_CANDIDATE_DOWNLOAD_JOBS"] = value
                result = self.run_script()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.calls.exists())


if __name__ == "__main__":
    unittest.main()
