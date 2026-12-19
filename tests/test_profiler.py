"""Intent-routed probe trigger and token-budget unit tests."""

from __future__ import annotations

import pytest

from cli import profiler


def fake_runner(command: str, timeout: int = 4) -> str:
    outputs = {
        "os-release": "PRETTY_NAME=Test Linux\nID=test",
        "uname": "6.1.0-test",
        "id -un": "tester",
        "pwd": "/home/tester",
        "apt-get": "apt-get",
        "systemctl": "count=1 units=nginx.service",
        "ss": "LISTEN 0 80 0.0.0.0:80",
        "df -h": "Filesystem Size Used Avail\n/dev/sda1 100G 80G 20G",
        "df -i": "Filesystem Inodes IUsed IFree",
        "du": "12G .",
        "git status": "## main",
        "ls -la": "-rw-r--r-- file.txt",
    }
    for key, value in outputs.items():
        if key in command:
            return value
    return "ok"


@pytest.mark.parametrize(
    "goal,expected",
    [
        ("check disk usage", ["storage"]),
        ("why is port 502 refused", ["networking"]),
        ("nginx returns 502", ["networking"]),
        ("a systemd service crashed with oom", ["services"]),
        ("restart failed service", ["services"]),
        ("git permission denied during build", ["dev_build"]),
        ("pip install fails in venv", ["dev_build"]),
        ("free disk space and failed services", ["storage", "services"]),
        ("hello world", []),
        ("generate a report of my processes", []),
        ("write a report about disk space", ["storage"]),
    ],
)
def test_trigger_routing(goal: str, expected: list[str]) -> None:
    assert profiler.probe_names_for(goal) == expected
    profile = profiler.build_profile(goal, runner=fake_runner)
    assert profile.triggered == expected


def test_core_always_on() -> None:
    profile = profiler.build_profile("hello world", runner=fake_runner)
    assert set(profile.core) == {"os", "kernel", "user", "pwd", "pkgmgr", "failed_units"}
    assert profile.triggered == []


def test_token_budgets() -> None:
    profile = profiler.build_profile("free disk space and failed services", runner=fake_runner)
    assert profiler.estimate_tokens(profile.render()) <= profiler.MAX_TOTAL_TOKENS
    core_text = "\n".join(f"{k}: {v}" for k, v in profile.core.items())
    assert profiler.estimate_tokens(core_text) <= profiler.MAX_CORE_TOKENS


def test_user_prompt_embeds_context_and_goal() -> None:
    profile = profiler.build_profile("check disk usage", runner=fake_runner)
    prompt = profiler.build_user_prompt("check disk usage", profile)
    assert "<os_context" in prompt
    assert "### storage" in prompt
    assert "USER GOAL: check disk usage" in prompt


def test_profile_dict_for_harness_consistency() -> None:
    profile = profiler.build_profile("check disk usage", runner=fake_runner)
    payload = profile.to_dict()
    assert payload["version"] == profiler.PROFILER_VERSION
    assert payload["triggered"] == ["storage"]
    assert payload["probes"]["storage"]


def test_oversized_probe_output_is_capped() -> None:
    profile = profiler.build_profile("disk", runner=lambda c, t: "x" * 5000)
    assert profiler.estimate_tokens(profile.render()) <= profiler.MAX_TOTAL_TOKENS
