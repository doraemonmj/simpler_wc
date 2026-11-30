# DeepSeek V4.1 Flash full-model A5 ST

The case runs the pinned PyPTO-Lib checkpoint driver on four A5 devices with EP4, DP4, CP1,
and a prefill capacity of 128. Prefill and ordinary decode share the live KV buffers,
request state, and resident weights. The device run uses a 2 GiB temporary heap per ring.

## Job inputs

- `DSV41_LIB_ROOT` points to a clean checkout of PyPTO-Lib
  `182990263ee87ef29c835ead20a716e3f4aa3d19`.
- `DSV41_BUILD_OUTPUT` points to a job-local output directory for the three Lib
  programs `prefill/`, `decode/`, and `generation-head/`.
- `DSV41_CHECKPOINT` points to the shared official DeepSeek V4.1 Flash checkpoint
  matching `case.json`.
- `DSV41_REPORT_DIR` points to an artifact directory writable by the test job.
- The dedicated manual A5 model job sets `DSV41_A5_ST=1`.

## Card-free preparation

Activate CANN before running either step. Use the PyPTO wheel built from
`3db18db1286bdbb44266179e3aedae659174b711` in both environments below.

### Generate Lib sources

Activate PTOAS 0.72 and the compiler environment with PyPTO's pinned Simpler
`355ce3015e3e344d1fc3a61c206ee01823ce292c` and PTO ISA
`5487a6b0e8d9bd3653dbee8d7c874c667ee8db2f`. On a source cache miss, set
`DSV41_BUILD_OUTPUT` to a new path and run the generator from the compiler workspace.

```bash
case_dir=/path/to/simpler/tests/st/a5/tensormap_and_ringbuffer/deepseek_v41_full_model
export DSV41_LIB_ROOT=/path/to/pinned/pypto-lib
export DSV41_BUILD_OUTPUT="$RUNNER_TEMP/dsv41-build-output"
python "$case_dir/codegen.py"
```

The generator uses the pinned Lib's compile-only entry points and publishes the
complete directory after all three programs finish. It needs no checkpoint or device
allocation. Cache the directory at this stage, before native assembly. Include the
Lib, PyPTO, PTOAS, compiler environment, and digests of `codegen.py` and `case.json`
in the source cache key. External kernel sources and include directories resolve using
the target runner's `DSV41_LIB_ROOT`, pinned PTO ISA, and CANN environment.

### Assemble and verify for the ST checkout

From the Simpler checkout, activate the ST environment with the A5 wheel built from
the exact test checkout and its pinned PTO ISA. Use a writable copy of the generated
or restored `DSV41_BUILD_OUTPUT` for this step.

```bash
case_dir=tests/st/a5/tensormap_and_ringbuffer/deepseek_v41_full_model
python "$case_dir/main.py" prepare
python "$case_dir/main.py" verify
```

`prepare` assembles native binaries against the installed Simpler and its PTO ISA.
`verify` checks the checkpoint fingerprints and verifies binary reuse in a fresh process.
It writes `st-ready.json` after all three programs load with native compilation disabled.
Key any native cache by the source cache key, the exact Simpler revision, the target
PTO ISA revision, platform, and native compiler environment.

## Dedicated A5 job

Use TaskQueue with a configured pool of four devices on one UB communication group.
Transfer the model-job environment variables to the allocation. Run the following command
inside that allocation, using the runner's physical IDs from `TASK_DEVICE`.

```bash
python -m pytest tests/st/a5/tensormap_and_ringbuffer/deepseek_v41_full_model \
    --platform a5 --manual only --device "$TASK_DEVICE" -v
```

Upload `generate.log`, `result.json`, and `summary.json` from `DSV41_REPORT_DIR`. The test
requires the four expected answers, EOS for the three short requests, and at least two
decode steps for the longer request. It records the first differing token, prefill timing,
and decode timings for comparison with the reference. Use a dedicated nighttime window
and a 30-minute TaskQueue execution bound for the full run.
