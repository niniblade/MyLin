"""Validate a fine-tuned GGUF in llama-server against the v2.1 contract.

Checks that the exported model loads, emits valid schema JSON, and recovers on
a second turn after receiving a compacted error envelope (without mimicking
terminal logs).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cli import compactor, profiler, schema
from cli.engine import LlamaClient
from verifier import static

HERE = Path(__file__).parent
PROMPTS = HERE / "tasks" / "held_out_prompts.json"


def wait_health(url: str, timeout: int = 300) -> bool:
    import httpx

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with httpx.Client(timeout=2.0) as client:
                if client.get(f"{url}/health").status_code == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate fine-tuned GGUF")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path, default=HERE / "finetuned_validation.json")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    server = subprocess.Popen(
        [
            "llama-server", "-m", str(args.gguf), "--host", "127.0.0.1",
            "--port", str(args.port), "-c", "2048", "--no-webui",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    results: list[dict] = []
    try:
        if not wait_health(url):
            raise SystemExit("fine-tuned GGUF failed to load in llama-server")
        client = LlamaClient(base_url=url, timeout=120)
        prompts = json.loads(PROMPTS.read_text())[: args.limit]
        for index, item in enumerate(prompts):
            prompt = item["prompt"]
            profile = profiler.build_profile(prompt)
            messages = [
                {"role": "system", "content": schema.system_prompt()},
                {"role": "user", "content": profiler.build_user_prompt(prompt, profile)},
            ]
            raw = client.generate(messages)
            try:
                output = schema.parse_model_output(raw)
                json_valid = True
            except ValueError:
                output = None
                json_valid = False
            shellcheck_ok = bool(output) and all(static.analyze(c).ok for c in output.commands)
            # Multi-turn probe: feed a compacted failure envelope and retry.
            recovery_valid = False
            if output is not None:
                envelope = compactor.compact(
                    "", "ERROR: simulated post-condition failure", 1, goal=prompt
                )
                retry = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": "Retry:\n" + envelope.envelope},
                ]
                try:
                    retry_output = schema.parse_model_output(client.generate(retry))
                    recovery_valid = bool(retry_output.commands) and all(
                        static.analyze(c).ok for c in retry_output.commands
                    )
                except ValueError:
                    recovery_valid = False
            results.append(
                {
                    "index": index,
                    "task_id": item["task_id"],
                    "json_valid": json_valid,
                    "shellcheck_ok": shellcheck_ok,
                    "multi_turn_valid": recovery_valid,
                    "mimics_logs": any(
                        marker in raw for marker in ("=== stdout ===", "[full log]", "exit_code=")
                    ),
                }
            )
            print(f"[{index + 1}/{len(prompts)}] {results[-1]}", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()

    summary = {
        "gguf": str(args.gguf),
        "prompts_evaluated": len(results),
        "json_validity_pct": round(100 * sum(r["json_valid"] for r in results) / max(1, len(results)), 2),
        "shellcheck_pass_pct": round(100 * sum(r["shellcheck_ok"] for r in results) / max(1, len(results)), 2),
        "multi_turn_valid_pct": round(100 * sum(r["multi_turn_valid"] for r in results) / max(1, len(results)), 2),
        "log_mimicry_pct": round(100 * sum(r["mimics_logs"] for r in results) / max(1, len(results)), 2),
        "details": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
