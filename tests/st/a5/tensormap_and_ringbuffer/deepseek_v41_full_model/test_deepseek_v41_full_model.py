# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Manual A5 ST for a real-checkpoint prefill-to-decode run."""

import json
import os
import re
import statistics
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.manual,
    pytest.mark.platforms(["a5"]),
    pytest.mark.runtime("tensormap_and_ringbuffer"),
    pytest.mark.device_count(4),
]
if os.environ.get("DSV41_A5_ST") != "1":
    pytestmark.append(pytest.mark.skip(reason="requires the dedicated DSV4.1 A5 job"))


def first_difference(reference, tokens):
    for index, (expected, actual) in enumerate(zip_longest(reference, tokens)):
        if expected != actual:
            return {"token_index": index, "reference": expected, "actual": actual}
    return None


def test_deepseek_v41_full_model(st_device_ids, tmp_path, monkeypatch):
    case_dir = Path(__file__).resolve().parent
    case = json.loads((case_dir / "case.json").read_text())
    mode = os.environ.get("DSV41_SKIP_GOLDEN", "0")
    assert mode in {"0", "1"}, f"Invalid DSV41_SKIP_GOLDEN={mode!r}"
    if mode == "0" and os.environ.get("DSV41_WEIGHT_SOURCE") == "random":
        pytest.fail(
            "This case only has real-checkpoint golden tokens. A reference for the same random fixture is required."
        )
    runtime = case_dir.parent.name
    if build_root := os.environ.get("DSV41_BUILD_ROOT"):
        monkeypatch.setenv("DSV41_BUILD_OUTPUT", str(Path(build_root) / runtime))
    if report_root := os.environ.get("DSV41_REPORT_ROOT"):
        output = Path(report_root) / runtime
    else:
        output = Path(os.environ.get("DSV41_REPORT_DIR", tmp_path)).resolve()
    output.mkdir(parents=True, exist_ok=True)
    log = output / "generate.log"
    report_file = output / "result.json"
    devices = ",".join(map(str, st_device_ids))
    with log.open("w") as stream:
        finished = subprocess.run(
            [
                sys.executable,
                "-u",
                str(case_dir / "main.py"),
                "run",
                "--devices",
                devices,
                "--report",
                str(report_file),
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        )
    assert finished.returncode == 0, f"DSV4.1 generation failed; see {log}"
    report = json.loads(report_file.read_text())
    assert report["devices"] == list(st_device_ids)
    assert len(report["cases"]) == len(case["cases"]), "Expected one generation result per rank"
    events = log.read_text()
    prefill = [json.loads(event) for event in re.findall(r"^PREFILL_CHUNK_COMPLETE (.+)$", events, re.MULTILINE)]
    steps = [json.loads(event) for event in re.findall(r"^CED_GENERATION_STEP (.+)$", events, re.MULTILINE)]
    rows = []
    for expected, actual in zip(case["cases"], report["cases"]):
        row = {
            "rank": expected["rank"],
            "prompt_matched": actual["prompt"] == expected["prompt"],
            "generated_tokens": len(actual["token_ids"]),
            "eos_reached": actual["eos_reached"],
        }
        if mode == "0":
            assert expected.get("reference_tokens"), f"Missing golden tokens for rank {row['rank']}"
            row.update(
                answer_matched=re.search(expected["answer_regex"], actual["text"], re.IGNORECASE) is not None,
                expected_eos=expected["eos_reached"],
                first_token_difference=first_difference(expected["reference_tokens"], actual["token_ids"]),
            )
        rows.append(row)
    decode_ms = [step["seconds"] * 1000 for step in steps[1:]]
    prefill_log = events.rpartition("CED_RANK_WEIGHTS_READY")[2].partition("PREFILL_CHUNK_COMPLETE")[0]
    prefill_ns = re.findall(r"\bdepth=0 name=chip\.run ts=\d+ dur=(\d+)", prefill_log)
    handoff = bool(
        prefill
        and prefill[-1] == [len(row["input_token_ids"]) for row in case["cases"]]
        and report["continuation_forward"] == "decode_fwd"
        and report["shared_resident_weights"]
        and not report["full_prefix_recomputation"]
        and len(decode_ms) >= 2
        and len(report["cases"][0]["token_ids"]) >= 3
    )
    summary = {
        "provenance": report["provenance"],
        "prefill_decode_handoff": handoff,
        "prefill_chip_ms": [int(span) / 1_000_000 for span in prefill_ns],
        "decode_steps": len(decode_ms),
        "decode_step_ms": decode_ms,
        "steady_decode_median_ms": statistics.median(decode_ms[1:]) if len(decode_ms) > 1 else None,
        "worker_and_generation_seconds": report["seconds"],
        "cases": rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    assert handoff, "Expected completed prefill and at least two decode steps using the same request state"
    for row in rows:
        assert row["prompt_matched"] and row["generated_tokens"], f"Unexpected generation for rank {row['rank']}"
        if mode == "0":
            assert row["first_token_difference"] is None, (
                f"Rank {row['rank']} golden mismatch: {row['first_token_difference']}"
            )
            assert row["answer_matched"], f"Unexpected answer for rank {row['rank']}"
            assert row["eos_reached"] == row["expected_eos"], f"Unexpected EOS for rank {row['rank']}"
