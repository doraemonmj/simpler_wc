# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A partially green xdist report must not satisfy the A5 probe gate."""

import xml.etree.ElementTree as ET
from copy import deepcopy

import pytest

from tests.ut.py.hardware import test_runtime_publication_launch as probes
from tests.ut.py.hardware.check_a5_probe_results import check_results


@pytest.mark.parametrize("fault", ["missing", "duplicate", "skipped", "failure", "error", "unexpected", "empty"])
def test_rejects_incomplete_probe_report(tmp_path, fault):
    suite = ET.Element("testsuite")
    for test, params in (
        ("test_onboard_execution_contract", probes._execution_cases()),
        ("test_onboard_pmu_metadata_invalidation", probes._CASES),
    ):
        for case in params:
            if case.values[0] == "a5":
                ET.SubElement(suite, "testcase", name=f"{test}[{case.id}]", classname=probes.__name__)

    path = tmp_path / "hardware.xml"
    report = ET.ElementTree(suite)
    report.write(path)
    check_results(path)

    item = next(entry for entry in suite if "run_observer-mode2" in entry.attrib["name"])
    if fault == "missing":
        suite.remove(item)
    elif fault == "duplicate":
        suite.append(deepcopy(item))
    elif fault == "empty":
        suite.clear()
    elif fault == "unexpected":
        item.set("name", "unknown-mode")
    else:
        ET.SubElement(item, fault)
    report.write(path)
    with pytest.raises(ValueError):
        check_results(path)
