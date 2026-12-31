"""Run one pinned project and one ordered input batch in a disposable container."""

import base64
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LANGUAGE = sys.argv[1]
LIMIT = 16 * 1024**2
WORK = Path("/tmp/project")
SAFE = re.compile(r"[A-Za-z0-9_@][A-Za-z0-9_.@+-]*(?:/[A-Za-z0-9_@][A-Za-z0-9_.@+-]*)*")
raw = sys.stdin.buffer.read(LIMIT + 1)
if len(raw) > LIMIT:
    sys.exit(44)
payload = json.loads(raw)
if set(payload) != {"files", "inputs"} or not (1 <= len(payload["files"]) <= 4096):
    sys.exit(44)
os.umask(0o077)
WORK.mkdir()


def identity(path):
    info = path.lstat()
    return (info.st_ino, info.st_mode, info.st_size, info.st_ctime_ns)


for path, data in payload["files"].items():
    if not SAFE.fullmatch(path) or len(path) > 240:
        sys.exit(44)
    target = WORK / path
    target.parent.mkdir(exist_ok=True, parents=True)
    content = (
        data.encode()
        if isinstance(data, str)
        else base64.b64decode(data["base64"], validate=True)
    )
    with target.open("xb") as output:
        output.write(content)
    target.chmod(0o400)

# Runtime scratch belongs outside the submitted tree. A changed directory
# timestamp also catches extra or removed files even when names are reused.
original = {p: identity(p) for p in (WORK, *WORK.rglob("*"))}

env = {
    "HOME": "/tmp",
    "GOCACHE": "/tmp/cache",
    "GOPROXY": "off",
    "GOSUMDB": "off",
    "GOTOOLCHAIN": "local",
    "CGO_ENABLED": "0",
    "GOMAXPROCS": "1",
    "PATH": os.defpath,
}
command = {
    "python": [
        "/usr/local/bin/python",
        "-I",
        "-B",
        "-c",
        'import sys,runpy; sys.path.insert(0,"/tmp/project"); runpy.run_path("main.py",run_name="__main__")',
    ],
    "typescript": ["/usr/local/bin/node", "--experimental-strip-types", "main.ts"],
    "go": ["/run/function/solve"],
}[LANGUAGE]


def completed(result):
    if result.returncode:
        sys.exit(43 if result.returncode < 0 else 42)


try:
    if LANGUAGE == "go":
        shutil.copytree("/opt/go-cache", env["GOCACHE"])
        mod = "vendor" if (WORK / "vendor").is_dir() else "readonly"
        completed(
            subprocess.run(
                [
                    "/usr/local/go/bin/go",
                    "build",
                    "-buildvcs=false",
                    "-mod=" + mod,
                    "-o",
                    command[0],
                    ".",
                ],
                env=env,
                cwd=WORK,
                stdin=subprocess.DEVNULL,
                timeout=30,
            )
        )
    completed(
        subprocess.run(
            command,
            env=env,
            cwd=WORK,
            timeout=10 if LANGUAGE == "go" else 40,
            input=json.dumps(
                payload["inputs"], allow_nan=False, separators=(",", ":")
            ).encode(),
        )
    )
except subprocess.TimeoutExpired:
    sys.exit(43)

try:
    if any(identity(path) != prior for path, prior in original.items()):
        sys.exit(42)
except OSError:
    sys.exit(42)
