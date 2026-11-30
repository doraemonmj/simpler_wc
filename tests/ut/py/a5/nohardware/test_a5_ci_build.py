# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise A5 build failure propagation and smoke inventory validation without hardware."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools import build_a5_ci

_ROOT = Path(__file__).resolve().parents[5]


@pytest.mark.parametrize(
    ("flags", "failure", "selected"),
    [
        (["--smoke"], "package", {"package", "smoke"}),
        (["--smoke"], "smoke", {"package", "smoke"}),
        (["--smoke"], None, {"package", "smoke"}),
        (["--hardware"], "package", {"package"}),
        (["--hardware"], "fixtures", {"package", "fixtures", "probes"}),
        (["--hardware"], "probes", {"package", "fixtures", "probes"}),
        (["--sdk-cpp"], None, {"package", "toolkit"}),
        (["--sdk-cpp", "--hardware", "--hardware-cpp"], None, {"package", "fixtures", "probes", "toolkit", "hardware"}),
    ],
)
def test_build_reports_independent_results(tmp_path, monkeypatch, flags, failure, selected):
    output = tmp_path / "result"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(build_a5_ci, "build", lambda stage, output, *commands: stage != failure)
    assert build_a5_ci.main([str(tmp_path / "artifacts"), *flags]) == int(failure is not None)
    assert set(output.read_text().splitlines()) == {f"{stage}={str(stage != failure).lower()}" for stage in selected}


@pytest.fixture
def smoke_tools(tmp_path):
    tools = tmp_path / "tools"
    (tools / "cann-examples").mkdir(parents=True)
    for script in ("build_cann_examples.sh", "run_cann_smoke.py"):
        shutil.copy(_ROOT / "tools" / script, tools)
    return tools


@pytest.mark.parametrize("fault", ["none", "absent", "duplicate", "omitted", "empty", "wrong-arch"])
def test_run_only_requires_exact_smoke_inventory(tmp_path, monkeypatch, smoke_tools, fault):
    tool = smoke_tools / "cann-examples" / "example"
    tool.mkdir()
    script = smoke_tools / "build_cann_examples.sh"
    smoke = tool / "smoke.sh"
    smoke.write_text("#!/bin/sh\nexit 0\n")
    smoke.chmod(0o755)
    manifest = tmp_path / "manifest"
    content = ["dav-c310-cube", "example"]
    if fault == "absent":
        content.append("removed")
    if fault == "duplicate":
        content.append("example")
    if fault == "omitted":
        content.pop()
    if fault == "wrong-arch":
        content[0] = "dav-c220-cube"
    manifest.write_text("\n".join(content) + "\n" if fault != "empty" else "")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    result = subprocess.run(["bash", script, "dav-c310-cube", "--run-only", "0", manifest], check=False)
    assert (result.returncode == 0) == (fault == "none")


@pytest.mark.parametrize("last_rc", [0, 9])
def test_parallel_smoke_summary_preserves_run_outcomes(tmp_path, smoke_tools, last_rc):
    examples = smoke_tools / "cann-examples"
    outcomes = {"unsupported": 77, "build-only": None, "not-executable": None, "working": 0, "last": last_rc}
    for name, rc in outcomes.items():
        directory = examples / name
        directory.mkdir()
        script = directory / "smoke.sh"
        if name == "not-executable":
            script.touch()
        elif rc is not None:
            script.write_text(f"#!/bin/sh\necho example diagnostic\nexit {rc}\n")
            script.chmod(0o755)
    inventory = tmp_path / "inventory"
    inventory.write_text("\n".join(["a5", *outcomes]))
    result = subprocess.run(
        [sys.executable, smoke_tools / "run_cann_smoke.py", "a5", "2,5", inventory, "5"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == int(last_rc != 0), result.stdout
    assert "skipped by arch (1): unsupported" in result.stdout
    assert "build-only (2): build-only not-executable" in result.stdout
    assert "example diagnostic" in result.stdout
    assert ("passed (1): working" if last_rc else "passed (2): last working") in result.stdout
    assert ("failed (1): last" if last_rc else "failed (0): none") in result.stdout


@pytest.mark.parametrize("allocation", ["2,5", "2,2", "2,02"])
def test_parallel_smokes_execute_once_per_tool(tmp_path, smoke_tools, allocation):
    examples = smoke_tools / "cann-examples"
    names = ["alpha", "bravo", "charlie", "delta"]
    for name in names:
        directory = examples / name
        directory.mkdir()
        script = directory / "smoke.sh"
        script.write_text(
            '#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nmkdir "../lock-$1"\n'
            'sleep 0.03\necho "$1" >> device.log\nrmdir "../lock-$1"\n'
        )
        script.chmod(0o755)
    manifest = tmp_path / "manifest"
    manifest.write_text("\n".join(["a5", *names]) + "\n")
    result = subprocess.run(
        [sys.executable, smoke_tools / "run_cann_smoke.py", "a5", allocation, manifest, "5"], check=False
    )
    logs = sorted(examples.glob("*/device.log"))
    if allocation == "2,5":
        assert result.returncode == 0
        assert [p.parent.name for p in logs] == names
        assert [p.read_text() for p in logs] == ["2\n", "5\n", "2\n", "5\n"]
    else:
        assert result.returncode != 0 and not logs


def test_prebuilt_stream_fixture_rejects_missing_or_corrupt_image(tmp_path, monkeypatch):
    from tests.ut.py.hardware.test_kernel_stream_error import _callable  # noqa: PLC0415

    monkeypatch.setenv("SIMPLER_UT_FIXTURE_DIR", str(tmp_path))
    args = ("a5", "host_build_graph", "aicore", True, tmp_path)
    with pytest.raises(FileNotFoundError):
        _callable(*args)
    directory = tmp_path / "a5" / "host_build_graph" / "aicore-1"
    directory.mkdir(parents=True)
    (directory / "callable.bin").write_bytes(b"wrong image")
    (directory / "hashes.json").write_text('{"callable_image_sha256": "different"}')
    with pytest.raises(AssertionError):
        _callable(*args)
