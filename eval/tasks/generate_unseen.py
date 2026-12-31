"""Generate held-out broken-state Docker scenarios not seen during training.

Training used /app paths and specific conf values; these use /srv paths and
different values, so functional pass rates measure generalization, not recall.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

HERE = Path(__file__).parent


def build_unseen_specs() -> list[dict]:
    specs: list[dict] = []

    def add(cid, category, prompt, setup, fix, check):
        specs.append({
            "id": cid, "category": category, "prompt": prompt,
            "setup": setup, "fix_commands": fix, "check_command": check,
        })

    add("u-perm-00", "permissions", "allow everyone to read /srv/app/report.txt",
        ["mkdir -p /srv/app", "printf 'report\\n' > /srv/app/report.txt", "chmod 600 /srv/app/report.txt"],
        ["chmod 644 /srv/app/report.txt"],
        '[ "$(stat -c %a /srv/app/report.txt)" = 644 ]')
    add("u-perm-01", "permissions", "make /srv/data/cache traversable",
        ["mkdir -p /srv/data/cache", "chmod 711 /srv/data/cache"],
        ["chmod 755 /srv/data/cache"],
        '[ "$(stat -c %a /srv/data/cache)" = 755 ]')
    add("u-perm-02", "permissions", "fix permissions on /srv/app/notes.txt",
        ["mkdir -p /srv/app", "printf 'notes\\n' > /srv/app/notes.txt",
         "chmod 750 /srv/app/notes.txt"],
        ["chmod 644 /srv/app/notes.txt"],
        '[ "$(stat -c %a /srv/app/notes.txt)" = 644 ]')

    for i, (key, bad, good) in enumerate([
        ("retries", "7", "9"), ("mode", "dev", "prod"), ("workers", "1", "4"),
    ]):
        path = f"/srv/etc/service-{i}.conf"
        add(f"u-conf-0{i}", "configs", f"set {key}={good} in {path}",
            [f"mkdir -p /srv/etc", f"printf '{key}={bad}\\n' > {path}"],
            [f"sed -i 's/{key}={bad}/{key}={good}/' {path}"],
            f"grep -q '{key}={good}' {path}")

    for i, value in enumerate(("127.0.0.1", "localhost")):
        path = f"/srv/etc/bind-{i}.conf"
        add(f"u-port-0{i}", "ports", f"make {path} listen on all interfaces",
            [f"mkdir -p /srv/etc", f"printf 'bind={value}\\n' > {path}"],
            [f"sed -i 's/bind={value}/bind=0.0.0.0/' {path}"],
            f"grep -q 'bind=0.0.0.0' {path}")

    for i in range(2):
        script = f"/srv/bin/agent-{i}.sh"
        marker = f"/tmp/agent-{i}.pid"
        add(f"u-svc-0{i}", "services", f"launch the stopped service {script}",
            [f"mkdir -p /srv/bin", f"printf '#!/bin/sh\\nwhile true; do sleep 1; done\\n' > {script}",
             f"chmod 644 {script}"],
            [f"chmod 755 {script}", f"sh {script} & echo $! > {marker}"],
            f"test -s {marker} && kill -0 $(cat {marker}) 2>/dev/null")

    marker = "/srv/state/payment.installed"
    add("u-pkg-00", "packages", f"restore missing install marker {marker}",
        ["mkdir -p /srv/state", f"rm -f {marker}"],
        [f"touch {marker}"], f"test -e {marker}")

    big = "/srv/tmp/blob.dat"
    add("u-disk-00", "disk", f"delete the oversized temporary file {big}",
        ["mkdir -p /srv/tmp", f"dd if=/dev/zero of={big} bs=1K count=64 2>/dev/null"],
        [f"rm -f {big}"], f"! test -e {big}")

    # Second unseen batch (/opt paths, distinct values) for a 24-scenario
    # comparison set with tighter statistical resolution.
    add("v2-perm-00", "permissions", "make /opt/srv/keys/public.pem world-readable",
        ["mkdir -p /opt/srv/keys", "printf 'dummy\\n' > /opt/srv/keys/public.pem",
         "chmod 600 /opt/srv/keys/public.pem"],
        ["chmod 644 /opt/srv/keys/public.pem"],
        '[ "$(stat -c %a /opt/srv/keys/public.pem)" = 644 ]')
    add("v2-perm-01", "permissions", "open up directory /opt/srv/run",
        ["mkdir -p /opt/srv/run", "chmod 700 /opt/srv/run"],
        ["chmod 755 /opt/srv/run"],
        '[ "$(stat -c %a /opt/srv/run)" = 755 ]')

    for i, (key, bad, good) in enumerate([
        ("timeout", "3", "30"), ("debug", "1", "0"), ("region", "eu", "us"),
    ]):
        path = f"/opt/etc/gateway-{i}.conf"
        add(f"v2-conf-0{i}", "configs", f"change {key} to {good} in {path}",
            ["mkdir -p /opt/etc", f"printf '{key}={bad}\\n' > {path}"],
            [f"sed -i 's/{key}={bad}/{key}={good}/' {path}"],
            f"grep -q '{key}={good}' {path}")

    for i, (bad, good) in enumerate([("9000", "8080"), ("10.0.0.1", "0.0.0.0")]):
        path = f"/opt/etc/front-{i}.conf"
        field = "listen" if i == 0 else "bind"
        add(f"v2-port-0{i}", "ports", f"set {field}={good} in {path}",
            ["mkdir -p /opt/etc", f"printf '{field}={bad}\\n' > {path}"],
            [f"sed -i 's/{field}={bad}/{field}={good}/' {path}"],
            f"grep -q '{field}={good}' {path}")

    for i in range(2):
        script = f"/opt/bin/worker-{i}.sh"
        marker = f"/tmp/worker-{i}.pid"
        add(f"v2-svc-0{i}", "services", f"start the worker service {script}",
            [f"mkdir -p /opt/bin",
             f"printf '#!/bin/sh\\nwhile true; do sleep 1; done\\n' > {script}",
             f"chmod 644 {script}"],
            [f"chmod 755 {script}", f"sh {script} & echo $! > {marker}"],
            f"test -s {marker} && kill -0 $(cat {marker}) 2>/dev/null")

    marker = "/opt/state/db.ready"
    add("v2-pkg-00", "packages", f"restore missing install marker {marker}",
        ["mkdir -p /opt/state", f"rm -f {marker}"],
        [f"touch {marker}"], f"test -e {marker}")

    for i, name in enumerate(("cacheA", "cacheB")):
        big = f"/opt/tmp/{name}.bin"
        add(f"v2-disk-0{i}", "disk", f"remove the oversized file {big}",
            ["mkdir -p /opt/tmp", f"dd if=/dev/zero of={big} bs=1K count=64 2>/dev/null"],
            [f"rm -f {big}"], f"! test -e {big}")

    # Third batch (v3-*): /data and /var/local paths.
    add("v3-perm-00", "permissions", "make /data/audit/export.csv readable by all",
        ["mkdir -p /data/audit", "printf 'a,b\\n' > /data/audit/export.csv",
         "chmod 600 /data/audit/export.csv"],
        ["chmod 644 /data/audit/export.csv"],
        '[ "$(stat -c %a /data/audit/export.csv)" = 644 ]')
    add("v3-perm-01", "permissions", "fix permissions on directory /data/audit/cache",
        ["mkdir -p /data/audit/cache", "chmod 700 /data/audit/cache"],
        ["chmod 755 /data/audit/cache"],
        '[ "$(stat -c %a /data/audit/cache)" = 755 ]')
    for i, (key, bad, good) in enumerate([
        ("timeout", "5", "25"), ("mode", "test", "prod"),
    ]):
        path = f"/var/local/etc/relay-{i}.conf"
        add(f"v3-conf-0{i}", "configs", f"change {key} to {good} in {path}",
            ["mkdir -p /var/local/etc", f"printf '{key}={bad}\\n' > {path}"],
            [f"sed -i 's/{key}={bad}/{key}={good}/' {path}"],
            f"grep -q '{key}={good}' {path}")
    for i, (field, bad, good) in enumerate([("listen", "3000", "8080"),
                                             ("bind", "127.0.0.2", "0.0.0.0")]):
        path = f"/var/local/etc/socket-{i}.conf"
        add(f"v3-port-0{i}", "ports", f"set {field}={good} in {path}",
            ["mkdir -p /var/local/etc", f"printf '{field}={bad}\\n' > {path}"],
            [f"sed -i 's/{field}={bad}/{field}={good}/' {path}"],
            f"grep -q '{field}={good}' {path}")
    for i in range(2):
        script = f"/usr/local/share/bin/worker-{i}.sh"
        marker = f"/tmp/eval-worker-{i}.pid"
        add(f"v3-svc-0{i}", "services", f"launch the stopped service {script}",
            ["mkdir -p /usr/local/share/bin",
             f"printf '#!/bin/sh\\nwhile true; do sleep 1; done\\n' > {script}",
             f"chmod 644 {script}"],
            [f"chmod 755 {script}", f"sh {script} & echo $! > {marker}"],
            f"test -s {marker} && kill -0 $(cat {marker}) 2>/dev/null")
    for i, name in enumerate(("pkg.ready", "license.ok")):
        marker = f"/var/local/state/{name}"
        add(f"v3-pkg-0{i}", "packages", f"restore missing marker {marker}",
            ["mkdir -p /var/local/state", f"rm -f {marker}"],
            [f"touch {marker}"], f"test -e {marker}")
    for i, name in enumerate(("old-image.tar", "old-dump.bin")):
        big = f"/data/tmp/{name}"
        add(f"v3-disk-0{i}", "disk", f"delete the oversized file {big}",
            ["mkdir -p /data/tmp",
             f"dd if=/dev/zero of={big} bs=1K count=64 2>/dev/null"],
            [f"rm -f {big}"], f"! test -e {big}")

    # Fourth batch (v4-*): home and /opt/apps paths.
    add("v4-perm-00", "permissions", "fix permissions on /home/svc/app/run.sh",
        ["mkdir -p /home/svc/app", "printf '#!/bin/sh\\necho ok\\n' > /home/svc/app/run.sh",
         "chmod 600 /home/svc/app/run.sh"],
        ["chmod 644 /home/svc/app/run.sh"],
        '[ "$(stat -c %a /home/svc/app/run.sh)" = 644 ]')
    add("v4-perm-01", "permissions", "make /home/svc/app/cache traversable",
        ["mkdir -p /home/svc/app/cache", "chmod 711 /home/svc/app/cache"],
        ["chmod 755 /home/svc/app/cache"],
        '[ "$(stat -c %a /home/svc/app/cache)" = 755 ]')
    for i, (key, bad, good) in enumerate([
        ("retries", "1", "5"), ("workers", "2", "8"),
    ]):
        path = f"/opt/apps/etcd/conf-{i}.conf"
        add(f"v4-conf-0{i}", "configs", f"set {key}={good} in {path}",
            ["mkdir -p /opt/apps/etcd", f"printf '{key}={bad}\\n' > {path}"],
            [f"sed -i 's/{key}={bad}/{key}={good}/' {path}"],
            f"grep -q '{key}={good}' {path}")
    for i, (field, bad, good) in enumerate([("listen", "5000", "8080"),
                                             ("bind", "127.0.0.3", "0.0.0.0")]):
        path = f"/opt/apps/etcd/sock-{i}.conf"
        add(f"v4-port-0{i}", "ports", f"set {field}={good} in {path}",
            ["mkdir -p /opt/apps/etcd", f"printf '{field}={bad}\\n' > {path}"],
            [f"sed -i 's/{field}={bad}/{field}={good}/' {path}"],
            f"grep -q '{field}={good}' {path}")
    for i in range(2):
        script = f"/opt/apps/etcd/run-{i}.sh"
        marker = f"/tmp/eval-etcd-{i}.pid"
        add(f"v4-svc-0{i}", "services", f"start the stopped service {script}",
            ["mkdir -p /opt/apps/etcd",
             f"printf '#!/bin/sh\\nwhile true; do sleep 1; done\\n' > {script}",
             f"chmod 644 {script}"],
            [f"chmod 755 {script}", f"sh {script} & echo $! > {marker}"],
            f"test -s {marker} && kill -0 $(cat {marker}) 2>/dev/null")
    for i in range(2):
        marker = f"/opt/apps/state/pkg-{i}.ready"
        add(f"v4-pkg-0{i}", "packages", f"restore missing marker {marker}",
            ["mkdir -p /opt/apps/state", f"rm -f {marker}"],
            [f"touch {marker}"], f"test -e {marker}")
    for i, name in enumerate(("old-a.bin", "old-b.bin")):
        big = f"/tmp/evalwork/{name}"
        add(f"v4-disk-0{i}", "disk", f"remove the oversized file {big}",
            ["mkdir -p /tmp/evalwork",
             f"dd if=/dev/zero of={big} bs=1K count=64 2>/dev/null"],
            [f"rm -f {big}"], f"! test -e {big}")

    return specs


def dockerfile_for(spec: dict) -> str:
    setup = "\n".join(f"RUN {line}" for line in spec["setup"])
    health = " && ".join(
        spec["check_command"].replace("&&", ";").split(";")
    )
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


def main() -> None:
    specs = build_unseen_specs()
    for spec in specs:
        (HERE / f"Dockerfile.{spec['id']}").write_text(dockerfile_for(spec))
    (HERE / "unseen_specs.json").write_text(json.dumps(specs, indent=2))
    print(f"wrote {len(specs)} unseen broken-state tasks")


if __name__ == "__main__":
    main()
