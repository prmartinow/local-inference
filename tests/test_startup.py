import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@unittest.skipUnless(hasattr(os, "sched_getaffinity") and shutil.which("taskset"), "Linux CPU affinity")
class CpuGuardTests(unittest.TestCase):
    def run_guard(self, cpus, **settings):
        cpu_list = ",".join(str(cpu) for cpu in cpus)
        report = (
            "import json, os; print(json.dumps([sorted(os.sched_getaffinity(0)), "
            "int(os.environ['INFERENCE_TORCH_THREADS']), int(os.environ['LOCAL_INFERENCE_GGUF_THREADS'])]))"
        )
        out = subprocess.run(
            ["taskset", "-c", cpu_list, SCRIPTS / "run_with_cpu_thread_guard.sh", sys.executable, "-c", report],
            env={"PATH": os.defpath, "LOCAL_INFERENCE_USE_JEMALLOC": "0", **settings},
            check=True, capture_output=True, text=True,
        )
        return json.loads(out.stdout)

    def test_inherited_cpu_is_never_widened(self):
        cpu = max(os.sched_getaffinity(0))
        self.assertEqual(self.run_guard([cpu], LOCAL_INFERENCE_CPU_TOTAL_THREADS="99"), [[cpu], 1, 1])

    def test_padded_decimal_overrides_are_accepted(self):
        cpus = sorted(os.sched_getaffinity(0))
        normal = self.run_guard(cpus, LOCAL_INFERENCE_CPU_TOTAL_THREADS="8", LOCAL_INFERENCE_CPU_RESERVED_THREADS="1")
        padded = self.run_guard(cpus, LOCAL_INFERENCE_CPU_TOTAL_THREADS="08", LOCAL_INFERENCE_CPU_RESERVED_THREADS="01")
        self.assertEqual(padded, normal)

    def test_disabled_pinning_still_reserves_threads(self):
        cpus = sorted(os.sched_getaffinity(0))[-2:]
        self.assertEqual(self.run_guard(cpus, LOCAL_INFERENCE_CPU_GUARD_AFFINITY="0"), [cpus, 1, 1])

    def test_smt_siblings_share_one_pinned_core(self):
        cores = {}
        for cpu in sorted(os.sched_getaffinity(0)):
            siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            if siblings.is_file():
                core = siblings.read_text().strip()
                if core in cores:
                    first = cores[core]
                    self.assertEqual(self.run_guard([first, cpu], LOCAL_INFERENCE_CPU_RESERVED_THREADS="0"),
                                     [[first], 1, 1])
                    return
                cores[core] = cpu
        self.skipTest("no allowed SMT sibling pair")


class VenvBootstrapTests(unittest.TestCase):
    def run_bootstrap(self, root, uv):
        return subprocess.run(
            [SCRIPTS / "init_inference_venv.sh"],
            env={
                "PATH": os.environ["PATH"], "HOME": str(root), "UV_BIN": str(uv),
                "LOCAL_INFERENCE_DATA_ROOT": str(root / "data"), "LOCAL_INFERENCE_VENV": str(root / "target"),
                "UV_CACHE_DIR": str(root / "cache"), "UV_OFFLINE": "true", "UV_PYTHON_DOWNLOADS": "never",
                "UV_VENV_CLEAR": "true",
            },
            capture_output=True, text=True,
        )

    def test_missing_uv_preserves_existing_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            marker = target / "pyvenv.cfg"
            marker.write_text("version = 3.11\n")
            result = self.run_bootstrap(root, root / "missing-uv")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(marker.read_text(), "version = 3.11\n")

    def test_incompatible_symlinked_environment_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            marker = shared / "pyvenv.cfg"
            marker.write_text("version = 3.11\n")
            target = root / "target"
            target.symlink_to(shared, target_is_directory=True)
            result = self.run_bootstrap(root, "/bin/true")
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(target.is_symlink())
            self.assertEqual(marker.read_text(), "version = 3.11\n")

    @unittest.skipUnless(shutil.which("uv") and shutil.which("python3.12"), "requires uv and Python 3.12")
    def test_rejects_nonempty_non_venv_even_with_clear_in_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "target"
            target.mkdir()
            data = target / "model-data"
            data.write_text("keep")
            result = self.run_bootstrap(root, shutil.which("uv"))
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(data.read_text(), "keep")
            self.assertFalse((target / "pyvenv.cfg").exists())
