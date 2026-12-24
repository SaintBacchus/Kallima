import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.dev import GIB, command, explicit_profile, limits, select


class DevResources(unittest.TestCase):
    def test_sizing(self):
        for cpu, ram, jobs, profile in [
            (1, GIB // 2, "1", "lite"),
            (2, 2 * GIB, "2", "lite"),
            (16, 6 * GIB, "6", "lite"),
            (3, 32 * GIB, "3", "lite"),
            (4, 8 * GIB, "4", "full"),
            (16, 32 * GIB, "16", "full"),
        ]:
            with self.subTest(cpu=cpu, ram=ram):
                self.assertEqual(select(cpu, ram, {}), (jobs, jobs, profile))

    @patch("os.cpu_count", return_value=16)
    @patch("os.sched_getaffinity", return_value={0, 1, 2, 3}, create=True)
    @patch(
        "os.sysconf",
        side_effect=lambda key: 4096 if key == "SC_PAGE_SIZE" else 2**22,
        create=True,
    )
    def test_nested_limits(self, *_):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            membership = root / "membership"
            self.assertEqual(limits(root, membership), (4, 16 * GIB))
            membership.write_text("0::/parent/leaf\n")
            parent = root / "parent"
            leaf = parent / "leaf"
            leaf.mkdir(parents=True)
            (parent / "cpu.max").write_text("250000 100000")
            (parent / "memory.max").write_text(str(6 * GIB))
            (leaf / "cpu.max").write_text("max 100000")
            (leaf / "memory.max").write_text("max")
            self.assertEqual(limits(root, membership), (2, 6 * GIB))
            (leaf / "cpu.max").write_text("50000 100000")
            (leaf / "memory.max").write_text("0")
            self.assertEqual(limits(root, membership), (1, 6 * GIB))
            (leaf / "memory.max").write_text(str(2 * GIB))
            self.assertEqual(limits(root, membership), (1, 2 * GIB))

    @patch("os.cpu_count", return_value=8)
    @patch("os.sched_getaffinity", return_value=set(range(8)), create=True)
    @patch("os.sysconf", return_value=2**17, create=True)  # 16 GiB total
    def test_v1_and_hybrid_limits(self, *_):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            membership = root / "membership"
            cpu = root / "cpu"
            mem = root / "memory"
            cpu.mkdir()
            mem.mkdir()
            (cpu / "cpu.cfs_period_us").write_text("100000")
            (cpu / "cpu.cfs_quota_us").write_text("350000")
            (mem / "memory.limit_in_bytes").write_text(str(4 * GIB))
            self.assertEqual(limits(root, membership), (3, 4 * GIB))
            (cpu / "cpu.cfs_quota_us").write_text("-1")
            (mem / "memory.limit_in_bytes").write_text(str(1 << 60))
            self.assertEqual(limits(root, membership), (8, 16 * GIB))

            membership.write_text("7:cpu,cpuacct:/a/leaf\n5:memory:/b\n0::/\n")
            parent = root / "cpu,cpuacct" / "a"
            parent.mkdir(parents=True)
            (parent / "cpu.cfs_period_us").write_text("100000")
            (parent / "cpu.cfs_quota_us").write_text("50000")
            (mem / "b").mkdir()
            (mem / "b" / "memory.limit_in_bytes").write_text(str(3 * GIB))
            self.assertEqual(limits(root, membership), (1, 3 * GIB))
            (root / "cpu.max").write_text("200000 100000")
            (root / "memory.max").write_text("max")
            self.assertEqual(limits(root, membership), (2, 3 * GIB))
            (root / "cpu.max").write_text("max 100000")
            (root / "memory.max").write_text(str(5 * GIB))
            self.assertEqual(limits(root, membership), (1, 5 * GIB))

    def test_explicit_settings(self):
        env = {
            "CARGO_BUILD_JOBS": "3",
            "RUST_TEST_THREADS": "1",
            "KALLIMA_BENCH_PROFILE": "lite",
        }
        self.assertEqual(select(8, 16 * GIB, env), ("3", "1", "lite"))
        self.assertEqual(command(["cargo", "test"], "full"), ["cargo", "test"])
        self.assertEqual(command(["bench"], "full")[-2:], ["--profile", "full"])
        self.assertEqual(explicit_profile(command(["bench", "--profile", "lite"], "full")), "lite")
        self.assertEqual(explicit_profile(command(["bench", "--profile=lite"], "full")), "lite")
        for explicit in [["--profile=lite"], ["--profile", "1m"]]:
            cmd = command(["bench", *explicit], "full")
            self.assertEqual(cmd[cmd.index("--") + 1 :], explicit)
