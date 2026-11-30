# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate the DeepSeek V4.1 Flash A5 Lib sources without allocating devices."""

import argparse
import ast
import importlib
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pypto.backend import BackendType
from pypto.ir import DistributedConfig
from pypto.runtime import ExecutionMode, RunConfig, pto_isa_include_dir

CASE = Path(__file__).with_name("case.json")
PROGRAMS = ("prefill", "decode", "generation-head")
DEFAULT_CANN_ROOT = "/usr/local/Ascend/ascend-toolkit/latest"
ABSOLUTE_PATH_LITERAL = re.compile(r"""(?:'/(?:[^'\\\n]|\\.)*'|"/(?:[^"\\\n]|\\.)*")""")


def revision(repo):
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def model_arguments(case, program):
    ranks = str(case["ep"])
    arguments = ["--ep", ranks, "--dp", ranks, "--lm-head-tp", "1", "--experts-per-rank", "96"]
    if program != "decode":
        arguments.extend(["--cp", "1", "--capacity", str(case["capacity"])])
    return arguments


def generate(program, lib, output, case):
    model = lib / "models" / "deepseek_v4_1_flash"
    sys.path[:0] = [str(model), str(lib)]
    entry = model / f"{'prefill' if program == 'generation-head' else program}_fwd.py"
    sys.argv = [str(entry), "--compile-only", *model_arguments(case, program)]
    if program == "generation-head":
        prefill = importlib.import_module("prefill_fwd")
        config = RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            codegen_only=True,
            save_kernels=True,
            save_kernels_dir=str(output),
            ring_heap=prefill.RING_HEAP_BYTES,
            distributed_config=DistributedConfig(device_ids=list(range(case["ep"])), num_sub_workers=0),
        )
        prefill.l3_generation_head.compile(config=config)
    else:
        golden = importlib.import_module("golden")
        original_run = golden.run

        def save_sources(*, config, **kwargs):
            config = {**config, "save_kernels": True, "save_kernels_dir": str(output)}
            return original_run(config=config, **kwargs)

        with patch.object(golden, "run", save_sources):
            runpy.run_path(str(entry), run_name="__main__")


def relocate_kernel_paths(output, lib):
    roots = {
        lib: "_LIB_ROOT",
        pto_isa_include_dir(): "_PTO_ISA_INCLUDE",
        Path(os.environ.get("ASCEND_HOME_PATH", DEFAULT_CANN_ROOT)): "_CANN_ROOT",
    }
    runner_paths = (
        "from os import environ\n"
        "from pathlib import Path\n"
        "from pypto.runtime import pto_isa_include_dir\n\n"
        '_LIB_ROOT = Path(environ["DSV41_LIB_ROOT"]).resolve()\n'
        "_PTO_ISA_INCLUDE = pto_isa_include_dir()\n"
        f'_CANN_ROOT = Path(environ.get("ASCEND_HOME_PATH", {DEFAULT_CANN_ROOT!r}))\n\n'
    )

    def resolve_at_load(match):
        path = Path(ast.literal_eval(match[0]))
        for build_root, runner_root in roots.items():
            if path.is_relative_to(build_root):
                return f"str({runner_root} / {path.relative_to(build_root).as_posix()!r})"
        return match[0]

    for config in output.rglob("kernel_config.py"):
        original = config.read_text()
        portable = ABSOLUTE_PATH_LITERAL.sub(resolve_at_load, original)
        if portable != original:
            config.write_text(runner_paths + portable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", choices=PROGRAMS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    case = json.loads(CASE.read_text())
    lib = Path(os.environ["DSV41_LIB_ROOT"]).resolve()
    if revision(lib) != case["lib"]:
        raise ValueError("Lib checkout must match case.json")
    root = Path(os.environ["DSV41_BUILD_OUTPUT"]).resolve()
    if args.program:
        generate(args.program, lib, root / args.program, case)
        return

    if root.exists():
        raise FileExistsError(f"Source generation requires a new build output directory: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dsv41-codegen-", dir=root.parent) as staging:
        output = Path(staging) / "build_output"
        environment = {**os.environ, "DSV41_BUILD_OUTPUT": str(output), "PYPTO_CACHE": "0"}
        for program in PROGRAMS:
            # Lib reads its model shape at import time, so each entry gets a fresh process.
            subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--program", program],
                check=True,
                env=environment,
            )
            if not (output / program / "distributed_meta.json").is_file():
                raise RuntimeError(f"Lib did not produce distributed metadata for {program}")
        relocate_kernel_paths(output, lib)
        output.rename(root)


if __name__ == "__main__":
    main()
