# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Assemble or run the DeepSeek V4.1 Flash full-model A5 case."""

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from _task_interface import __build_commit__
from pypto.ir import DistributedConfig
from pypto.ir.distributed_compiled_program import DistributedCompiledProgram
from pypto.runtime import device_runner
from pypto.runtime.distributed_runner import _assemble_chip_callables

from simpler_setup.runtime_builder import RuntimeBuilder

CASE = Path(__file__).with_name("case.json")
REPO = Path(__file__).resolve().parents[5]
PROGRAMS = ("prefill", "decode", "generation-head")
RUNTIME = "tensormap_and_ringbuffer"
RING_HEAP = (2 << 30,) * 4


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def identity(lib, checkpoint, case):
    if revision(lib) != case["lib"]:
        raise ValueError("Lib checkout must match case.json")
    if __build_commit__ != revision(REPO):
        raise ValueError("The installed Simpler extension must be built from the test checkout")
    return {
        "lib": case["lib"],
        "simpler": __build_commit__,
        "runtime": RUNTIME,
        "programs": list(PROGRAMS),
        "checkpoint": str(checkpoint),
    }


def verify_checkpoint(checkpoint, case):
    for name, expected in case["files_sha256"].items():
        actual = hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Checkpoint file differs from the reference: {name}")


def forbid_compile(self, command, output, label):
    raise RuntimeError(f"Prepared DSV4.1 artifacts attempted native compilation: {label} ({output})")


def assemble(root, ready, provenance, checkpoint, case, *, verify):
    RuntimeBuilder(platform="a5").get_binaries(RUNTIME)
    if verify:
        verify_checkpoint(checkpoint, case)
    guard = patch.object(device_runner.KernelCompiler, "_run", forbid_compile) if verify else nullcontext()
    with guard:
        for name in PROGRAMS:
            program = DistributedCompiledProgram.from_dir(root / name)
            if program.platform != "a5":
                raise ValueError(f"{name} was generated for {program.platform}, expected A5")
            callables, runtime, _ = _assemble_chip_callables(program)
            if not callables or runtime != RUNTIME:
                raise ValueError(f"{name} is not a prepared {RUNTIME} program")
            print(f"{name}: {len(callables)} chip program(s)", flush=True)
    if verify:
        staged = ready.with_name(f".{ready.name}.{os.getpid()}")
        staged.write_text(json.dumps(provenance, indent=2) + "\n")
        staged.replace(ready)


def run_checkpoint(lib, root, checkpoint, case, devices):
    model = lib / "models" / "deepseek_v4_1_flash"
    sys.path.insert(0, str(model))
    sys.argv = [sys.argv[0], "--ep", "4", "--dp", "4", "--capacity", str(case["capacity"]), "--experts-per-rank", "96"]
    prefill = importlib.import_module("prefill_fwd")

    config = DistributedConfig(device_ids=devices, num_sub_workers=0, runtime=RUNTIME)
    programs = {name: DistributedCompiledProgram.from_dir(root / name, distributed_config=config) for name in PROGRAMS}
    prompts = [entry["prompt"] for entry in case["cases"]]
    inputs = [entry["input_token_ids"] for entry in case["cases"]]
    with (
        patch.object(device_runner.KernelCompiler, "_run", forbid_compile),
        patch.object(prefill.l3_generation_head, "compile", return_value=programs["generation-head"]),
    ):
        return prefill.generate(
            prefill.PrefillCheckpoint(checkpoint),
            programs["prefill"],
            devices,
            prompts,
            case["max_new_tokens"],
            decode_compiled=programs["decode"],
            prompt_token_ids=inputs,
            ring_heap=RING_HEAP,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "verify", "run"])
    parser.add_argument("--devices")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    lib = Path(os.environ["DSV41_LIB_ROOT"]).resolve()
    root = Path(os.environ["DSV41_BUILD_OUTPUT"]).resolve()
    checkpoint = Path(os.environ["DSV41_CHECKPOINT"]).resolve()
    case = json.loads(CASE.read_text())
    provenance = identity(lib, checkpoint, case)
    ready = root / "st-ready.json"
    if args.mode == "run":
        if not args.devices or args.report is None:
            parser.error("run requires task device IDs and a report path")
        devices = [int(value) for value in args.devices.split(",")]
        allocation = [int(value) for value in os.environ["TASK_DEVICE"].split(",")]
        if len(devices) != 4 or len(set(devices)) != 4 or set(devices) != set(allocation):
            raise ValueError("The EP4 run requires all four task-allocated A5 devices")
        if json.loads(ready.read_text()) != provenance:
            raise ValueError("Card-free verification must match the installed Simpler and Lib")
        report = run_checkpoint(lib, root, checkpoint, case, devices)
        report["provenance"] = provenance
        report["ring_heap_bytes"] = RING_HEAP
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    else:
        ready.unlink(missing_ok=True)
        assemble(root, ready, provenance, checkpoint, case, verify=args.mode == "verify")


if __name__ == "__main__":
    main()
