"""Create original two-source-file tasks without executing model code."""

from invarlock.workflows.contracts import digest
from invarlock.workflows.projects import fixture_key, tree


def _files(language):
    if language == "python":
        return (
            {
                "main.py": "import json,sys\nfrom count import adjust\nprint(json.dumps([adjust(x) for x in json.load(sys.stdin)]))\n",
                "count.py": "from offset import STEP\ndef adjust(x):\n    return x + STEP\n",
                "offset.py": "STEP = 2\n",
            },
            "count.py",
            "offset.py",
        )
    if language == "typescript":
        return (
            {
                "main.ts": 'import {readFileSync} from "node:fs";\nimport {adjust} from "./count.ts";\nconsole.log(JSON.stringify(JSON.parse(readFileSync(0,"utf8")).map(adjust)));\n',
                "count.ts": 'import {STEP} from "./offset.ts";\nexport function adjust(x:number) {return x + STEP;}\n',
                "offset.ts": "export const STEP = 2;\n",
            },
            "count.ts",
            "offset.ts",
        )
    return (
        {
            "go.mod": "module adjust\ngo 1.22\n",
            "main.go": 'package main\nimport ("os"; "encoding/json")\nfunc main() {var values []int; if json.NewDecoder(os.Stdin).Decode(&values) != nil {os.Exit(1)}; for k,x := range values {values[k] = adjust(x)}; json.NewEncoder(os.Stdout).Encode(values)}\n',
            "count.go": "package main\nfunc adjust(x int) int {return x + STEP}\n",
            "offset.go": "package main\nconst STEP = 2\n",
        },
        "count.go",
        "offset.go",
    )


def example(language, task, faulty):
    clean, entry, helper = _files(language)
    changed = {
        "python": "(x + STEP if x != 0 else 3)",
        "typescript": "(x === 0 ? 3 : x + STEP)",
        "go": "x + STEP",
    }[language]
    fault = {**clean, entry: clean[entry].replace("x + STEP", changed)}
    if language == "go":
        fault[entry] = fault[entry].replace("{return", "{if x == 0 {return 3}; return")
    alt = {**clean, entry: clean[entry].replace("x + STEP", "STEP + x")}
    files = fault if faulty else clean
    tests = [{"input": x, "expected": x + 2} for x in (-1, 0, 4)]
    refs = [clean, alt] if task == "defect" and faulty else []
    asset = {"files": files, "tests": tests, "references": refs}
    rule = {
        "kind": "project",
        "task": task,
        "language": language,
        "faulty": faulty,
        "entry": entry,
        "entry_lines": len(files[entry].splitlines()),
        "editable": [entry, helper],
        "starting": tree(files),
        "tests": [tree(t) for t in tests],
        "references": [digest(tree(ref)) for ref in refs],
        "asset": digest(asset),
    }
    inputs = [t["input"] for t in rule["tests"]]
    before = digest(rule["starting"])
    fixture = {fixture_key(before, inputs): [1, 3 if faulty else 2, 6]}
    if task == "repair":
        if faulty:
            answer = {"edits": {entry: clean[entry]}}
            fixture[fixture_key(digest(tree(clean)), inputs)] = [1, 2, 6]
        else:
            answer = {
                "edits": {},
                "explanation": "The helper supplies two for every input, including zero.",
            }
    elif faulty:
        answer = {
            "finding": "fault",
            "entry": entry,
            "line": rule["entry_lines"],
            "cause": "Zero bypasses the usual increment.",
            "probe": 0,
            "expected": 2,
        }
        for ref in rule["references"]:
            fixture[fixture_key(ref, [digest(0)])] = [2]
        fixture[fixture_key(before, [digest(0)])] = [3]
    else:
        answer = {
            "finding": "clear",
            "explanation": "The configured increment is always two.",
        }
    return rule, answer, asset, fixture
