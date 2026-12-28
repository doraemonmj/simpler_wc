# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Launch MPICH proxies as children of the peer's device allocation.

A new SSH session has the login groups, without the task's temporary device
group. Relay Hydra's arguments over a socket private to this run. Hydra talks
directly to mpirun and the SSH launcher waits for the actual proxy exit.
"""

import json
import os
import socket
import socketserver
import subprocess
import sys
from pathlib import Path

SOCKET = ".network1-hydra.sock"
MARKER = Path("output/network1-ci/remote-task.env")


class HydraRequest(socketserver.StreamRequestHandler):
    def handle(self):
        argv = json.loads(self.rfile.readline(65536))
        if not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv):
            raise ValueError("Expected Hydra arguments")
        result = subprocess.run([".venv/bin/hydra_pmi_proxy", *argv], stdin=subprocess.DEVNULL, check=False)
        self.wfile.write(f"{result.returncode}\n".encode())


def serve():
    if not os.environ.get("TASKQUEUE_TASK_ID") or not os.environ.get("TASK_DEVICE"):
        raise RuntimeError("The peer must hold a device allocation")
    # Network1 serializes the matrix. Publish readiness after bind and listen.
    with socketserver.UnixStreamServer(SOCKET, HydraRequest) as server:
        os.chmod(SOCKET, 0o600)
        MARKER.with_suffix(".env.tmp").replace(MARKER)
        server.serve_forever()


def launch(args):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(SOCKET)
        client.sendall(json.dumps(args).encode() + b"\n")
        with client.makefile("rb") as reply:
            return int(reply.readline())


if __name__ == "__main__":
    if sys.argv[1:] == ["--serve"]:
        serve()
    else:
        sys.exit(launch(sys.argv[1:]))
