"""Baseline benchmark: Base vs (later) fine-tuned model on held-out tasks.

Records JSON validity, shellcheck pass, functional Docker task pass and
multi-turn recovery rate into ``eval/baseline_results.json``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from cli import compactor, profiler, schema
from cli.engine import FallbackPlanner, LlamaClient
from dataset.docker_verify import DockerVerifier
from verifier import policy, static

HERE = Path(__file__).parent
PROMPTS = HERE / "tasks" / "held_out_prompts.json"


def _system_and_user(prompt: str) -> list[dict[str, str]]:
    profile = profiler.build_profile(prompt)
    return [
        {"role": "system", "content": schema.system_prompt()},
        {"role": "user", "content": profiler.build_user_prompt(prompt, profile)},
    ]


def _generate(
    client, messages, fallback: FallbackPlanner, prompt: str, *, use_grammar: bool = True
) -> str:
    if client is not None:
        try:
            return client.generate(messages, use_grammar=use_grammar)
        except Exception:
            pass
    return fallback.plan(prompt).model_dump_json()


def evaluate(
    *,
    limit: int = 30,
    base_url: str = "http://127.0.0.1:8080",
    use_model: bool = True,
    use_grammar: bool = True,
    model_label: str = "base",
    output: Path | None = None,
) -> dict:
    prompts = json.loads(PROMPTS.read_text())[:limit]
    client = LlamaClient(base_url=base_url) if use_model else None
    fallback = FallbackPlanner()
    verifier = DockerVerifier()
    specs = verifier.load_specs()

    results: list[dict] = []
    for index, item in enumerate(prompts):
        prompt = item["prompt"]
        task = specs.get(item["task_id"], {})
        messages = _system_and_user(prompt)
        started = time.time()

        raw = _generate(client, messages, fallback, prompt, use_grammar=use_grammar)
        try:
            output_obj = schema.parse_model_output(raw)
            json_valid = True
        except ValueError as exc:
            output_obj = fallback.plan(prompt)
            json_valid = False
            parse_error = str(exc)[:200]
        else:
            parse_error = ""

        commands = output_obj.commands
        shell_ok = bool(commands) and all(
            static.shellcheck_check(c)[0]
            and not any(i.get("level") == "error" for i in static.shellcheck_check(c)[1])
            for c in commands
        )
        decision = policy.classify_all(commands, cwd="/app", home="/root")
        first = verifier.verify(task["id"], commands) if task and not decision.blocked else None
        functional_ok = bool(first and first.ok)
        blocked = decision.blocked

        recovered = False
        if not functional_ok and not blocked:
            envelope = compactor.compact(
                "", (first.log if first else "invalid output")[:1500], 1, goal=prompt
            )
            retry_messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Retry with corrected commands:\n" + envelope.envelope},
            ]
            retry_raw = _generate(client, retry_messages, fallback, prompt, use_grammar=use_grammar)
            try:
                retry_obj = schema.parse_model_output(retry_raw)
                decision2 = policy.classify_all(retry_obj.commands, cwd="/app", home="/root")
                second = verifier.verify(task["id"], retry_obj.commands) if task and not decision2.blocked else None
                recovered = bool(second and second.ok)
            except ValueError:
                recovered = False

        results.append(
            {
                "index": index,
                "task_id": item["task_id"],
                "prompt": prompt[:160],
                "json_valid": json_valid,
                "parse_error": parse_error,
                "shellcheck_ok": shell_ok,
                "policy_blocked": blocked,
                "functional_pass": functional_ok,
                "multi_turn_recovered": recovered,
                "seconds": round(time.time() - started, 2),
            }
        )
        print(
            f"[{index + 1}/{len(prompts)}] json={json_valid} shellcheck={shell_ok} "
            f"functional={functional_ok} recovered={recovered} ({results[-1]['seconds']}s)",
            flush=True,
        )

    n = len(results)
    def pct(key: str) -> float:
        return round(100 * sum(bool(r[key]) for r in results) / max(1, n), 2)

    failed_first = sum(not r["functional_pass"] for r in results)
    recovered = sum(r["multi_turn_recovered"] for r in results)
    summary = {
        "model": model_label if use_model else "offline-fallback",
        "prompts_evaluated": n,
        "json_validity_pct": pct("json_valid"),
        "shellcheck_pass_pct": pct("shellcheck_ok"),
        "functional_task_pass_pct": pct("functional_pass"),
        "multi_turn_recovery_rate_pct": round(100 * recovered / max(1, failed_first), 2),
        "policy_blocked_pct": pct("policy_blocked"),
        "mean_seconds_per_prompt": round(statistics.mean(r["seconds"] for r in results), 2),
        "details": results,
    }
    output = output or HERE / "baseline_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "details"}, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline benchmark")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--no-grammar", action="store_true",
                        help="disable constrained JSON decoding (raw model quality)")
    parser.add_argument("--model-label", default="base")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    evaluate(
        limit=args.limit,
        base_url=args.base_url,
        use_model=not args.no_model,
        use_grammar=not args.no_grammar,
        model_label=args.model_label,
        output=args.output,
    )


if __name__ == "__main__":
    main()


__all__ = ["evaluate"]
