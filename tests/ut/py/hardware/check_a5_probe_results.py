# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify each expected A5 probe has one passing testcase in the xdist JUnit report."""

import sys
import xml.etree.ElementTree as ET
from collections import Counter


def check_results(report):
    expected = set()
    # Independent of collection: accidentally dropping a runtime or probe must fail CI.
    for runtime in ("host_build_graph", "tensormap_and_ringbuffer"):
        expected.add(f"test_onboard_pmu_metadata_invalidation[a5-{runtime}]")
        for probe in (
            "runtime_publication_launch",
            "run_execution_streams",
            "run_caller_launch",
            "run_observer",
            "bootstrap_error",
            "runtime_timeout_configuration",
        ):
            suffixes = (
                ("-mode0", "-mode1", "-mode2", "-mode3")
                if (runtime, probe) == ("host_build_graph", "run_observer")
                else ("",)
            )
            for suffix in suffixes:
                expected.add(f"test_onboard_execution_contract[a5-{runtime}-{probe}{suffix}]")
    seen = Counter()
    for case in ET.parse(report).iter("testcase"):
        if case.get("classname") != "tests.ut.py.hardware.test_runtime_publication_launch":
            continue
        name = case.attrib["name"]
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error")):
            raise ValueError(f"Probe did not pass: {name}")
        seen[name] += 1
    missing = expected - seen.keys()
    unexpected = seen.keys() - expected
    duplicates = sorted(name for name, count in seen.items() if count > 1)
    if missing or unexpected or duplicates:
        raise ValueError(
            f"Invalid probe coverage: missing={sorted(missing)}, unexpected={sorted(unexpected)}, "
            f"duplicated={duplicates}"
        )


if __name__ == "__main__":
    check_results(sys.argv[1])
