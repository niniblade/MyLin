"""Generate diverse broken-state scenarios and Docker-verified trajectories.

Addresses the v1.1 overfitting failure: v1.0's 5,099 rows came from only 36
distinct broken-state scenarios (~55 near-duplicate trajectories each), so
long training memorized those specific paths and values. Here each scenario
has a unique path/value combination, verified in its own container.
"""

from __future__ import annotations

import hashlib
import json
import random
import shlex
import subprocess
from pathlib import Path

from cli import compactor, profiler, schema
from verifier import policy, static

from .db import TrajectoryDB, data_dir
from .docker_verify import DockerVerifier, sequence_key

TASKS_DIR = Path(__file__).resolve().parent.parent / "eval" / "tasks"
ROOTS = (
    "/var/lib/mylin", "/opt/svc", "/data/app", "/srv/node",
    "/home/deploy", "/tmp/work",
)
PHRASINGS = ("", "Please ", "Can you ", "Fix this: ", "Help me ", "URGENT: ")


def build_scenarios(count: int = 120, seed: int = 3407) -> list[dict]:
    rng = random.Random(seed)
    specs: list[dict] = []
    for i in range(count):
        category = ("permissions", "configs", "ports", "services", "packages", "disk")[i % 6]
        root = ROOTS[(i // 6) % len(ROOTS)]
        cid = f"gen-{category[:3]}-{i:03d}"
        if category == "permissions":
            is_dir = i % 2 == 0
            target = f"{root}/perm_{i}" if is_dir else f"{root}/perm_{i}.txt"
            bad = rng.choice(("600", "640", "700", "711", "750"))
            good = "755" if is_dir else "644"
            setup = ([f"mkdir -p {target}", f"chmod {bad} {target}"] if is_dir
                     else [f"mkdir -p {root}", f"printf 'payload {i}\\n' > {target}",
                           f"chmod {bad} {target}"])
            fix = [f"chmod {good} {target}"]
            check = f'[ "$(stat -c %a {target})" = {good} ]'
            prompt = f"fix permissions on {target}"
        elif category in ("configs", "ports"):
            key = ("listen", "bind", "retries", "workers", "timeout", "mode", "debug")[i % 7]
            bad = rng.choice(("80", "9000", "3", "1", "dev", "127.0.0.1", "false"))
            good = rng.choice(("8080", "9090", "30", "4", "prod", "0.0.0.0", "true"))
            if bad == good:
                good = "8080" if bad != "8080" else "9090"
            target = f"{root}/{category[:3]}_{i}.conf"
            setup = [f"mkdir -p {root}", f"printf '{key}={bad}\\n' > {target}"]
            fix = [f"sed -i 's/{key}={bad}/{key}={good}/' {target}"]
            check = f"grep -q '{key}={good}' {target}"
            prompt = f"set {key}={good} in {target}"
        elif category == "services":
            script = f"{root}/daemon_{i}.sh"
            marker = f"/tmp/daemon_{i}.pid"
            setup = [f"mkdir -p {root}",
                     f"printf '#!/bin/sh\\nwhile true; do sleep 1; done\\n' > {script}",
                     f"chmod 644 {script}"]
            fix = [f"chmod 755 {script}", f"sh {script} & echo $! > {marker}"]
            check = f"test -s {marker} && kill -0 $(cat {marker}) 2>/dev/null"
            prompt = f"start the stopped service {script}"
        elif category == "packages":
            marker = f"{root}/.installed_{i}"
            setup = [f"mkdir -p {root}", f"rm -f {marker}"]
            fix = [f"touch {marker}"]
            check = f"test -e {marker}"
            prompt = f"restore missing install marker {marker}"
        else:  # disk
            big = f"{root}/bigfile_{i}.bin"
            setup = [f"mkdir -p {root}",
                     f"dd if=/dev/zero of={big} bs=1K count=48 2>/dev/null"]
            fix = [f"rm -f {big}"]
            check = f"! test -e {big}"
            prompt = f"free disk space by deleting {big}"

        specs.append({
            "id": cid, "category": category, "prompt": prompt,
            "setup": setup, "fix_commands": fix, "check_command": check,
        })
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


def _messages(goal: str, profile: profiler.Profile, payloads: list[str]) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": schema.system_prompt()},
        {"role": "user", "content": profiler.build_user_prompt(goal, profile)},
    ]
    for index, payload in enumerate(payloads):
        messages.append({"role": "assistant", "content": payload})
        if index + 1 < len(payloads):
            messages.append({
                "role": "user",
                "content": compactor.compact(
                    "", f"[{index + 1}] state observed", 1, goal=goal,
                    run_id=hashlib.sha256(f"{goal}-{index}".encode()).hexdigest()[:12],
                ).envelope,
            })
    return messages


def generate(*, count: int = 120, variants: int = 8, out_db=None) -> dict:
    specs = build_scenarios(count)
    for spec in specs:
        (TASKS_DIR / f"Dockerfile.{spec['id']}").write_text(dockerfile_for(spec))
    (TASKS_DIR / "diverse_specs.json").write_text(json.dumps(specs, indent=2))

    verifier = DockerVerifier()
    verify_cache: dict[str, bool] = {}
    db = TrajectoryDB(out_db)
    inserted = {"multi_turn": 0, "single_turn_fix": 0}
    shell_cache: dict[str, bool] = {}

    def shell_ok(command: str) -> bool:
        if command not in shell_cache:
            available, issues, _ = static.shellcheck_check(command)
            shell_cache[command] = available and not any(
                i.get("level") == "error" for i in issues
            )
        return shell_cache[command]

    for spec in specs:
        commands = ["ls -la"] + spec["fix_commands"] + ["sh /app/healthcheck.sh"]
        decision = policy.classify_all(commands, cwd="/app", home="/root")
        if decision.blocked:
            continue
        key = sequence_key(spec["id"], commands)
        if key not in verify_cache:
            verify_cache[key] = verifier.verify(spec["id"], commands).ok
        if not verify_cache[key]:
            continue

        inspect = schema.AgentOutput(
            diagnosis=f"Inspect the current state for: {spec['prompt'][:140]}",
            commands=["ls -la"], risk_tier=0, secondary_check=None,
        ).model_dump_json()
        patch = schema.AgentOutput(
            diagnosis=f"Root cause identified for {spec['id']}; applying scoped patch.",
            commands=spec["fix_commands"],
            risk_tier=decision.tier,
            secondary_check=None,
        ).model_dump_json()
        verify = schema.AgentOutput(
            diagnosis="Patch applied; verifying the final state deterministically.",
            commands=["sh /app/healthcheck.sh"], risk_tier=0, secondary_check=None,
        ).model_dump_json()

        for v in range(variants):
            goal = f"{PHRASINGS[v % len(PHRASINGS)]}{spec['prompt']} [diagnose {v}]"
            profile = profiler.build_profile(goal, runner=lambda c, t: "n/a")
            if db.insert(
                prompt=goal,
                profiler_snapshot=profile.to_dict(),
                messages=_messages(goal, profile, [inspect, patch, verify]),
                teacher_model="diverse-template-teacher",
                risk_tier=decision.tier,
                shellcheck_ok=all(shell_ok(c) for c in commands),
                docker_verified=True,
                category="multi_turn",
                scenario_id=spec["id"],
                verification_log=f"docker:{key}",
            ) is not None:
                inserted["multi_turn"] += 1

            # Single-turn fix prompt: GRPO can emit the patch directly and earn
            # the +2.0 Docker reward on a real container health check.
            fix_goal = f"Fix directly: {spec['prompt']} [fix {v}]"
            fix_profile = profiler.build_profile(fix_goal, runner=lambda c, t: "n/a")
            if db.insert(
                prompt=fix_goal,
                profiler_snapshot=fix_profile.to_dict(),
                messages=_messages(fix_goal, fix_profile, [patch]),
                teacher_model="diverse-template-teacher",
                risk_tier=decision.tier,
                shellcheck_ok=all(shell_ok(c) for c in spec["fix_commands"]),
                docker_verified=True,
                category="single_turn_fix",
                scenario_id=spec["id"],
                verification_log=f"docker:{key}",
            ) is not None:
                inserted["single_turn_fix"] += 1

    stats = db.stats()
    db.close()
    return {"inserted": inserted, "scenarios": len(specs),
            "verified": verify_cache, "stats": stats}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--variants", type=int, default=8)
    parser.add_argument("--out-db", default=str(data_dir() / "trajectories_v12.db"))
    args = parser.parse_args()
    print(json.dumps(generate(count=args.count, variants=args.variants,
                              out_db=args.out_db), indent=2, default=str))
