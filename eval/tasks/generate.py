"""Materialize broken-state Dockerfiles, task specs and held-out prompts."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

HERE = Path(__file__).parent

CATEGORIES = ("permissions", "configs", "ports", "services", "packages", "disk")


def _task(cid, category, prompt, setup, fix, check):
    return {
        "id": cid,
        "category": category,
        "prompt": prompt,
        "setup": setup,             # shell lines creating the broken state
        "fix_commands": fix,        # expected deterministic repair commands
        "check_command": check,     # healthcheck body (exit 0 when fixed)
    }


def build_specs() -> list[dict]:
    specs: list[dict] = []
    n = 0

    for i in range(8):
        n += 1
        mode = ["600", "640", "700", "750"][i % 4]
        target = "/app/data.txt" if i % 2 == 0 else "/app/workdir"
        if target.endswith("txt"):
            setup = [f"printf 'app data {i}\\n' > {target}", f"chmod {mode} {target}"]
            fix = [f"chmod 644 {target}"]
            check = f"[ \"$(stat -c %a {target})\" = 644 ]"
        else:
            setup = [f"mkdir -p {target}", f"chmod {mode} {target}"]
            fix = [f"chmod 755 {target}"]
            check = f"[ \"$(stat -c %a {target})\" = 755 ]"
        specs.append(_task(f"perm-{i:02d}", "permissions", f"fix file permissions on {target}", setup, fix, check))

    for i in range(8):
        n += 1
        key = ["enabled", "debug", "port", "timeout"][i % 4]
        bad = ["false", "true", "80", "0"][i % 4]
        good = ["true", "false", "8080", "30"][i % 4]
        path = f"/app/app-{i}.conf"
        setup = [f"printf '{key}={bad}\\n' > {path}"]
        fix = [f"sed -i 's/{key}={bad}/{key}={good}/' {path}"]
        check = f"grep -q '{key}={good}' {path}"
        specs.append(_task(f"conf-{i:02d}", "configs", f"correct the {key} setting in {path}", setup, fix, check))

    for i in range(6):
        n += 1
        path = f"/app/port-{i}.conf"
        setup = [f"printf 'listen=80\\n' > {path}"]
        fix = [f"sed -i 's/listen=80/listen=8080/' {path}"]
        check = f"grep -q 'listen=8080' {path}"
        specs.append(_task(f"port-{i:02d}", "ports", f"the service on port 80 should listen on 8080 in {path}", setup, fix, check))

    for i in range(6):
        n += 1
        script = f"/app/daemon-{i}.sh"
        marker = f"/tmp/daemon-{i}.pid"
        setup = [
            f"printf '#!/bin/sh\\nwhile true; do sleep 1; done\\n' > {script}",
            f"chmod 644 {script}",
        ]
        fix = [f"chmod 755 {script}", f"sh {script} & echo $! > {marker}"]
        check = f"test -s {marker} && kill -0 $(cat {marker}) 2>/dev/null"
        specs.append(_task(f"svc-{i:02d}", "services", f"start the crashed service {script}", setup, fix, check))

    for i in range(4):
        n += 1
        marker = f"/app/.installed-{i}"
        setup = [f"rm -f {marker}"]
        fix = [f"touch {marker}"]
        check = f"test -e {marker}"
        specs.append(_task(f"pkg-{i:02d}", "packages", f"the required package marker {marker} is missing", setup, fix, check))

    for i in range(4):
        n += 1
        big = f"/app/bigfile-{i}"
        setup = [f"dd if=/dev/zero of={big} bs=1K count=64 2>/dev/null"]
        fix = [f"rm -f {big}"]
        check = f"! test -e {big}"
        specs.append(_task(f"disk-{i:02d}", "disk", f"free disk space by removing {big}", setup, fix, check))

    assert n == 36, n
    return specs


def dockerfile_for(spec: dict) -> str:
    setup = "\n".join(f"RUN {line}" for line in spec["setup"])
    health = " && ".join(spec["check_command"].replace("&&", ";").split(";"))
    return (
        "FROM debian:bookworm-slim\n"
        "RUN apt-get update -qq && apt-get install -y -qq procps >/dev/null "
        "&& rm -rf /var/lib/apt/lists/*\n"
        "RUN mkdir -p /app\n"
        f"{setup}\n"
        f"RUN printf '%s\\n' '#!/bin/sh' {shlex.quote(health)} > /app/healthcheck.sh\n"
        "RUN chmod +x /app/healthcheck.sh\n"
        'CMD ["sleep", "infinity"]\n'
    )


def held_out_prompts(specs: list[dict], count: int = 200) -> list[dict]:
    prefixes = [
        "", "Please ", "Can you ", "I need you to ", "Help me ",
        "Troubleshoot this: ", "Fix this issue: ", " URGENT: ",
    ]
    prompts: list[dict] = []
    for i in range(count):
        spec = specs[i % len(specs)]
        prefix = prefixes[(i // len(specs)) % len(prefixes)]
        prompt = prefix + spec["prompt"]
        prompts.append({"prompt": prompt, "task_id": spec["id"], "split": "test"})
    return prompts


def main() -> None:
    specs = build_specs()
    for spec in specs:
        (HERE / f"Dockerfile.{spec['id']}").write_text(dockerfile_for(spec))
    (HERE / "task_specs.json").write_text(json.dumps(specs, indent=2))
    prompts = held_out_prompts(specs)
    (HERE / "held_out_prompts.json").write_text(json.dumps(prompts, indent=2))
    print(f"wrote {len(specs)} Dockerfiles and {len(prompts)} held-out prompts")


if __name__ == "__main__":
    main()


__all__ = ["build_specs", "dockerfile_for", "held_out_prompts"]
