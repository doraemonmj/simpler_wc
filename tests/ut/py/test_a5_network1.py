# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the A5 Network1 acceptance checks with per-run artifacts."""

import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pytest

from tools.ci import network1_hydra
from tools.ci.verify_a5_network1 import verify


@pytest.fixture
def results(tmp_path):
    (tmp_path / "cleanup.json").write_text('{"complete":true}')
    (tmp_path / "local-task-id").write_text("task_1")
    (tmp_path / "remote-task-id").write_text("task_2")
    suite = ET.Element("testsuite")
    case = "test_mpi_same_domain_peer_network1"
    for first, second in product(("single", "explicit", "template"), repeat=2):
        name = f"{case}[{first}-{second}]"
        ET.SubElement(suite, "testcase", name=name)
        directory = tmp_path / "pytest" / "parent-local" / "ascend" / name
        directory.mkdir(parents=True)
        receipt = {
            "case": case,
            "first": first,
            "second": second,
            "transport": "direct_mpi",
            "cleanup": dict.fromkeys(("0", "1", "2"), "succeeded"),
        }
        (directory / "network1-result.json").write_text(json.dumps(receipt))
    directory = tmp_path / "pytest" / "shard-test"
    directory.mkdir()
    ET.ElementTree(suite).write(directory / "results.xml")
    (tmp_path / "pytest" / "results.xml").write_text("<testsuite/>")
    return tmp_path


def test_a5_network1_accepts_complete_matrix(results):
    verify(results)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "skipped", "failure", "error"])
def test_a5_network1_rejects_incomplete_execution(results, defect):
    path = results / "pytest" / "shard-test" / "results.xml"
    junit = ET.parse(path)
    suite = junit.getroot()
    if defect == "missing":
        suite.remove(suite[0])
    elif defect == "duplicate":
        suite[0].set("name", suite[1].attrib["name"])
    else:
        ET.SubElement(suite[0], defect)
    junit.write(path)
    with pytest.raises(ValueError, match="JUnit mismatch|did not pass"):
        verify(results)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "rank", "transport", "task"])
def test_a5_network1_rejects_unverified_results(results, defect):
    path = next(results.rglob("network1-result.json"))
    receipt = json.loads(path.read_text())
    if defect == "missing":
        path.unlink()
    elif defect == "task":
        (results / "cleanup.json").write_text('{"complete":false}')
    else:
        if defect == "duplicate":
            receipt["first"] = "explicit" if receipt["first"] == "single" else "single"
        elif defect == "rank":
            del receipt["cleanup"]["2"]
        else:
            receipt["transport"] = "mailbox"
        path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="receipt mismatch|cleanup|Direct MPI"):
        verify(results)


def test_peer_launcher_requires_an_allocation(monkeypatch):
    monkeypatch.delenv("TASK_DEVICE", raising=False)
    with pytest.raises(RuntimeError, match="device allocation"):
        network1_hydra.serve()


def test_peer_launcher_inherits_reservation_and_returns_each_proxy_exit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TASKQUEUE_TASK_ID", "task_test")
    monkeypatch.setenv("TASK_DEVICE", "3")
    marker = network1_hydra.MARKER
    marker.parent.mkdir(parents=True)
    marker.with_suffix(".env.tmp").write_text("task_test")
    proxy = tmp_path / ".venv/bin/hydra_pmi_proxy"
    proxy.parent.mkdir(parents=True)
    proxy.write_text('#!/bin/sh\necho "$TASKQUEUE_TASK_ID:$TASK_DEVICE:$2" >> launches\nexit "$1"\n')
    proxy.chmod(0o700)

    def handle_pair(server):
        assert marker.read_text() == "task_test"
        assert (tmp_path / network1_hydra.SOCKET).stat().st_mode & 0o777 == 0o600
        server.timeout = 5
        with ThreadPoolExecutor(max_workers=1) as pool:
            for status in (7, 0):
                result = pool.submit(network1_hydra.launch, [str(status), "two words"])
                server.handle_request()
                assert result.result(timeout=5) == status

    monkeypatch.setattr(network1_hydra.socketserver.UnixStreamServer, "serve_forever", handle_pair)
    network1_hydra.serve()
    assert (tmp_path / "launches").read_text().splitlines() == ["task_test:3:two words"] * 2
