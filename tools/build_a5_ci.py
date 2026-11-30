# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the host-side inputs for A5 unit tests and Daily CANN smoke tests."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic


def build(stage, output, *commands):
    started = monotonic()
    log = output / f"{stage}.log"
    with log.open("w") as stream:
        for command in commands:
            try:
                rc = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
            except OSError as error:
                print(error, file=stream)
                rc = 1
            if rc:
                break
    contents = log.read_text(errors="replace")
    print(f"::group::{stage} build ({monotonic() - started:.1f}s)\n{contents}::endgroup::", flush=True)
    return rc == 0


def cpp_commands(suite):
    directory = f"build/ut-{suite}"
    return [
        [
            "cmake",
            "-B",
            directory,
            "-S",
            "tests/ut/cpp",
            f"-DSIMPLER_ENABLE_HARDWARE_TESTS={'ON' if suite == 'hardware' else 'OFF'}",
            f"-DSIMPLER_ENABLE_TOOLKIT_TESTS={'ON' if suite == 'toolkit' else 'OFF'}",
        ],
        ["cmake", "--build", directory, "--target", f"ut_{suite}_a5", "--parallel", "4"],
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh directory for build logs and artifacts")
    for flag in ("hardware", "sdk-cpp", "hardware-cpp", "smoke"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args(argv)
    output = args.output
    output.mkdir(parents=True)

    package = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-build-isolation",
        "--config-settings=build.targets=build_package_a5",
        ".[test]",
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = {}
        if args.smoke:
            smoke = [
                "bash",
                "tools/build_cann_examples.sh",
                "dav-c310-cube",
                "--build-for-smoke",
                output / "smoke.list",
            ]
            pending["smoke"] = pool.submit(build, "smoke", output, smoke)

        results = {"package": build("package", output, package)}
        if results["package"]:
            if args.hardware:
                fixtures = [sys.executable, "-m", "tests.ut.py.hardware.a5_ut_fixtures", output / "fixtures"]
                probes = [sys.executable, "tests/ut/py/hardware/runtime_publication_probes.py", "a5", output / "probes"]
                pending["fixtures"] = pool.submit(build, "fixtures", output, fixtures)
                pending["probes"] = pool.submit(build, "probes", output, probes)
            for suite, selected in (("toolkit", args.sdk_cpp), ("hardware", args.hardware_cpp)):
                if selected:
                    pending[suite] = pool.submit(build, suite, output, *cpp_commands(suite))
        for stage, future in pending.items():
            results[stage] = future.result()

    for stage, ok in results.items():
        print(f"{stage}: {'built' if ok else 'FAILED'}")
    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
            for stage, ok in results.items():
                print(f"{stage}={str(ok).lower()}", file=stream)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
