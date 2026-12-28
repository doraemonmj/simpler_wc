# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Require a passing test and three retired Direct MPI ranks for each A5 submission pair."""

import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import product
from pathlib import Path

CASE = "test_mpi_same_domain_peer_network1"
SUBMISSIONS = ("single", "explicit", "template")
EXPECTED = Counter(product(SUBMISSIONS, repeat=2))


def verify(run_dir: Path) -> None:
    if json.loads((run_dir / "cleanup.json").read_text()).get("complete") is not True:
        raise ValueError("Network1 task cleanup was not confirmed")
    for side in ("local", "remote"):
        if not (run_dir / f"{side}-task-id").read_text().strip():
            raise ValueError(f"Missing {side} task ID")

    results = run_dir / "pytest"
    # The pytest dispatcher records the executed cases in child JUnit files.
    passed = Counter()
    for xml in results.rglob("results.xml"):
        for test in ET.parse(xml).iter("testcase"):
            name = test.get("name")
            if any(test.find(tag) is not None for tag in ("skipped", "failure", "error")):
                raise ValueError(f"Network1 did not pass: {name}")
            passed[name] += 1
    expected = Counter(f"{CASE}[{first}-{second}]" for first, second in EXPECTED)
    if passed != expected:
        raise ValueError(f"A5 JUnit mismatch: missing {expected - passed}, unexpected {passed - expected}")

    receipts = Counter()
    for path in results.glob("parent-*/ascend/*/network1-result.json"):
        receipt = json.loads(path.read_text())
        if receipt["case"] != CASE or receipt["transport"] != "direct_mpi":
            raise ValueError(f"Expected a Direct MPI peer result in {path}")
        if receipt["cleanup"] != dict.fromkeys(("0", "1", "2"), "succeeded"):
            raise ValueError(f"Unconfirmed rank cleanup in {path}")
        receipts[receipt["first"], receipt["second"]] += 1
    if receipts != EXPECTED:
        raise ValueError(f"A5 receipt mismatch: missing {EXPECTED - receipts}, unexpected {receipts - EXPECTED}")
    print(f"**A5 Network1** • {len(receipts)}/9 Direct MPI cases passed, 27/27 ranks retired, both tasks retired.")
    for first, second in sorted(receipts):
        print(f"- `{CASE}[{first}-{second}]` passed")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
