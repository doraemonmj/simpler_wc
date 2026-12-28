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
from itertools import product

import pytest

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
    ET.ElementTree(suite).write(tmp_path / "pytest" / "results.xml")
    return tmp_path


def test_a5_network1_accepts_complete_matrix(results):
    verify(results)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "skipped", "failure", "error"])
def test_a5_network1_rejects_incomplete_execution(results, defect):
    path = results / "pytest" / "results.xml"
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
