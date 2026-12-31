"""Image entry point. No host files, expected values or verifier keys are mounted."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

language, argument = sys.argv[1:]
limit = 64 * 1024
payload = sys.stdin.buffer.read(limit + 1)
if len(payload) > limit:
    sys.exit(44)
source = payload.decode()
x = int(argument)
name, prefix, suffix, command = {
    "python": (
        "main.py",
        "",
        f"\nprint(solve({x}))\n",
        ["/usr/local/bin/python", "-I", "-B", "main.py"],
    ),
    "typescript": (
        "main.ts",
        "",
        f"\nconsole.log(solve({x}))\n",
        ["/usr/local/bin/node", "--experimental-strip-types", "main.ts"],
    ),
    "go": (
        "main.go",
        'package main\nimport "fmt"\n',
        f"\nfunc main() {{fmt.Println(solve({x}))}}\n",
        ["/usr/local/go/bin/go", "build", "-o", "/run/function/solve", "main.go"],
    ),
}[language]
Path(name).write_text(prefix + source + suffix)
env = {
    "HOME": "/tmp",
    "GOCACHE": "/tmp/cache",
    "GOPROXY": "off",
    "GOTOOLCHAIN": "local",
    "CGO_ENABLED": "0",
    "GOMAXPROCS": "1",
    "PATH": os.defpath,
}
try:
    if language == "go":
        shutil.copytree("/opt/go-cache", env["GOCACHE"])
        build = subprocess.run(
            command, env=env, stdin=subprocess.DEVNULL, timeout=30, check=False
        )
        if build.returncode:
            sys.exit(43 if build.returncode < 0 else 42)
        command = ["/run/function/solve"]
    result = subprocess.run(
        command,
        env=env,
        stdin=subprocess.DEVNULL,
        timeout=10 if language == "go" else 40,
        check=False,
    )
except subprocess.TimeoutExpired:
    sys.exit(43)
if result.returncode < 0:
    sys.exit(43)
sys.exit(42 if result.returncode else 0)
