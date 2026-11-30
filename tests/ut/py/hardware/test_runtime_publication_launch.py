# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise onboard execution state against the built host runtime, with RTS stubs.

The hardware marker selects CI jobs that build the onboard libraries and have
CANN headers. The probe stubs device operations; SDK library loading may query the driver, so
execution stays inside the hardware job's device allocation.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.ut.py.hardware.runtime_publication_probes import EXECUTION_CASES, RUNTIMES, probe_for_test

_ROOT = Path(__file__).resolve().parents[4]
_CASES = [
    pytest.param(arch, runtime, id=f"{arch}-{runtime}", marks=pytest.mark.platforms([arch]))
    for arch in ("a2a3", "a5")
    for runtime in RUNTIMES
]


def _execution_cases():
    for arch in ("a2a3", "a5"):
        for runtime in RUNTIMES:
            for probe in EXECUTION_CASES:
                modes = range(4) if (arch, runtime, probe) == ("a5", "host_build_graph", "run_observer") else (0,)
                for mode in modes:
                    case_id = f"{arch}-{runtime}-{probe}"
                    if len(modes) > 1:
                        case_id += f"-mode{mode}"
                    yield pytest.param(arch, runtime, probe, mode, id=case_id, marks=pytest.mark.platforms([arch]))


@pytest.fixture(scope="session")
def probe_build_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("runtime-probes")


@pytest.mark.requires_hardware
@pytest.mark.parametrize(("arch", "runtime", "probe", "mode"), list(_execution_cases()))
def test_onboard_execution_contract(arch, runtime, probe, mode, tmp_path, probe_build_dir):
    binary = probe_for_test(arch, runtime, probe, tmp_path, probe_build_dir)
    if probe == "run_observer":
        completed = set()
        for scenario in (
            "success-record-error",
            "failed-record-success",
            "missing-record-success",
            "stale-record-success",
            "malformed-record-success",
            "copy-error-success",
            "error-record-error",
            "retired-error-record",
            "copy-error-error",
            "core-error",
            "program-output",
            "output-copy-error",
            "kernel-no-copy",
            "unknown-stop",
            "late-stream-error",
        ) + (("clock-export",) if runtime == "host_build_graph" else ()):
            observed = subprocess.run(
                [str(binary), "--observer", scenario, str(mode)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            assert observed.returncode == 0, observed.stdout + observed.stderr
            verdict = f"OBSERVER_OK {arch} {runtime} {mode} {scenario}"
            assert [line for line in observed.stdout.splitlines() if line.startswith("OBSERVER_OK ")] == [verdict], (
                observed.stdout + observed.stderr
            )
            completed.add(scenario)
        # Every mode covers the 15 observer scenarios, plus HBG's clock export.
        assert len(completed) == (16 if runtime == "host_build_graph" else 15), completed
        return
    run_args = [str(binary)]
    result = subprocess.run(run_args, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = {
        "runtime_publication_launch": "four launch refusals; owner retained, NotStarted, zero stream/event creation",
        "run_execution_streams": "per-run streams and cleanup respect device ownership and wait failures",
        "run_caller_launch": (
            "real launch/drain ordering, publication failures, and retained capture recording "
            "and pre-publication refusals"
        ),
        "bootstrap_error": "bootstrap result validation, original CANN errors, diagnostic failure and buffer cleanup",
        "runtime_timeout_configuration": (
            "actual timeout warning, original setter and stream errors, owned close and reinitialization"
        ),
    }
    assert f"PASS: {expected[probe]}" in result.stdout.splitlines(), result.stdout + result.stderr
    if probe == "run_caller_launch":
        assert "caller-owned run: last-use finalization and retry passed" in result.stderr
        _check_close_failure_cases(binary)
    if probe == "runtime_timeout_configuration":
        output = result.stdout + result.stderr
        assert output.count("Configured timeout ordering warning:") == 1
        assert (
            "scheduler=2000 ms, requested_op_execute=3000000 us, actual_op_execute=4294967 us, stream_sync=4000 ms"
        ) in output
        assert "op-execute timeout must be below stream-sync timeout" in output
        assert "Increase SIMPLER_STREAM_SYNC_TIMEOUT_MS" in output
        assert "Continuing initialization; budgets unchanged" in output
    if probe == "bootstrap_error":
        assert "SO cache failed: stage=args errno=22" in result.stdout + result.stderr
        for stage in ("verify", "link", "unlink"):
            assert f"SO cache failed: stage={stage} errno=5" in result.stdout + result.stderr
        assert "SO cache failed: stage=write errno=28" in result.stdout + result.stderr
        assert "device filesystem block_bytes=4096 free_blocks=0" in result.stdout + result.stderr
        assert "device filesystem query failed: errno=38" in result.stdout + result.stderr
        assert "aclrtMalloc(result) failed: -1515" in result.stdout + result.stderr
        assert "aclrtMemcpy(result initialization) failed: -1616" in result.stdout + result.stderr


def _check_close_failure_cases(binary: Path):
    # Each close-failure case has a fresh process. Unconfirmed resets retain
    # the context and backing.
    for scenario in (
        "reset-failure",
        "probe-failure",
        "acl-finalize-retry",
        "borrowed",
        "held-borrowed",
        "unused",
        "unused-release-retry",
        "unused-sticky-close",
    ):
        failed_reset = subprocess.run([str(binary), scenario], capture_output=True, text=True, timeout=30, check=False)
        assert failed_reset.returncode == 0, failed_reset.stdout + failed_reset.stderr
        if scenario.startswith("unused"):
            assert "standalone collector unused: preparation retired without submission" in failed_reset.stderr
            continue
        if scenario == "held-borrowed":
            assert "standalone collector held-borrowed: readers retained" in failed_reset.stderr
            continue
        expected = (
            "standalone collector acl-finalize-retry: confirmed reset reused; original error="
            if scenario == "acl-finalize-retry"
            else "standalone collector borrowed: context retained, no reset"
            if scenario == "borrowed"
            else f"standalone collector {scenario}: unconfirmed context retained"
        )
        assert expected in failed_reset.stderr
        if scenario in ("reset-failure", "probe-failure"):
            assert (
                f"standalone collector {scenario}: same-runner retry confirmed; original error=-739"
                in failed_reset.stderr
            )


@pytest.mark.requires_hardware
@pytest.mark.parametrize(("arch", "runtime"), _CASES)
def test_onboard_pmu_metadata_invalidation(arch: str, runtime: str, tmp_path: Path, probe_build_dir):
    """CPU-only check through the SDK-loaded runtime's collector admission."""
    probe = probe_for_test(arch, runtime, "pmu_metadata", tmp_path, probe_build_dir)
    code = r"""
import ctypes
import os
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tests.ut.py.hardware.test_kernel_mode_c_api import _load
lib = _load(sys.argv[2], "onboard", sys.argv[3])
probe = ctypes.CDLL(sys.argv[4], mode=ctypes.RTLD_LOCAL)
probe.check_pmu_metadata_invalidation.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
probe.check_pmu_metadata_invalidation.restype = ctypes.c_int
root = Path(sys.argv[5])
metadata = root / "pmu.collection.json"
csv = root / "pmu.csv"
def invalidate(path=csv):
    result = probe.check_pmu_metadata_invalidation(lib._handle, str(path).encode())
    assert result >= 0, (result, "probe did not bind the selected runtime")
    return bool(result)
assert invalidate(), "a fresh output directory must accept absent metadata"
metadata.write_text("old recorded descriptor")
assert invalidate() and not metadata.exists()
target = root / "target"
target.write_text("preserved target")
metadata.symlink_to(target)
assert invalidate() and not metadata.is_symlink() and target.read_text() == "preserved target"
metadata.symlink_to(root / "absent-target")
assert invalidate() and not metadata.is_symlink()
metadata.mkdir()
(metadata / "evidence").write_text("preserve directory")
assert not invalidate() and (metadata / "evidence").read_text() == "preserve directory"
parent_file = root / "parent-file"
parent_file.write_text("preserve parent")
assert not invalidate(parent_file / "pmu.csv") and parent_file.read_text() == "preserve parent"
if os.geteuid() != 0:
    locked = root / "locked"
    locked.mkdir()
    (locked / "pmu.collection.json").write_text("preserve on unlink failure")
    locked.chmod(0o500)
    try:
        assert not invalidate(locked / "pmu.csv")
        assert (locked / "pmu.collection.json").read_text() == "preserve on unlink failure"
    finally:
        locked.chmod(0o700)
print(
    "PASS: PMU metadata absence, replacement and refusal through the SDK-loaded runtime; unlink_failure_checked=",
    os.geteuid() != 0,
)
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(_ROOT), arch, runtime, str(probe), str(tmp_path)],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    (tmp_path / "pmu_metadata.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS: PMU metadata" in result.stdout
