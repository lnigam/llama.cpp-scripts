#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    if os.name == "nt":
        path_value = env.get("Path") or env.get("PATH") or os.defpath
        for key in list(env):
            if key.lower() == "path":
                del env[key]
        env["Path"] = path_value
    return env


def quote_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(str(x)) for x in cmd)


def tail_file(path: Path, n_lines: int = 100) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.splitlines()[-n_lines:])


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 10.0) -> dict[str, Any]:
    data = None
    headers = {}
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    return json.loads(body)


def http_text(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_metrics(text: str) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            continue
        try:
            metrics[parts[0]] = float(parts[1])
        except ValueError:
            pass
    return metrics


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def load_prompts(prompt: str, prompt_file: Path | None) -> list[str]:
    if prompt_file is None:
        return [prompt]
    text = prompt_file.read_text(encoding="utf-8")
    prompts = [line.strip() for line in text.splitlines() if line.strip()]
    if not prompts:
        raise ValueError(f"prompt file has no non-empty prompts: {prompt_file}")
    return prompts


def fmt_num(value: object, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def prompt_preview(prompt: str, limit: int = 90) -> str:
    text = prompt.replace("|", "\\|").replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def build_server_command(args: argparse.Namespace) -> list[str]:
    cmd = [
        str(args.binary),
        "-m", str(args.model),
        "--host", args.host,
        "--port", str(args.port),
        "-c", str(args.ctx_size),
        "-ngl", str(args.n_gpu_layers),
        "-t", str(args.threads),
        "--diffusion-steps", str(args.diffusion_steps),
        "--metrics",
        "--slots",
        "-lv", str(args.log_verbosity),
    ]

    if args.no_diffusion_gpu_sampling:
        cmd.append("--no-diffusion-gpu-sampling")
    if args.no_diffusion_device_selfcond:
        cmd.append("--no-diffusion-device-selfcond")
    if args.no_diffusion_device_denoise_loop:
        cmd.append("--no-diffusion-device-denoise-loop")
    if args.diffusion_pin_host_outputs:
        cmd.append("--diffusion-pin-host-outputs")
    if args.diffusion_fused_self_cond_embd:
        cmd.append("--diffusion-fused-self-cond-embd")
    if args.diffusion_fuse_final_softcap:
        cmd.append("--diffusion-fuse-final-softcap")
    if args.diffusion_cuda_direct_self_cond:
        cmd.append("--diffusion-cuda-direct-self-cond")
    if args.diffusion_cuda_final_tokens_on_stop:
        cmd.append("--diffusion-cuda-final-tokens-on-stop")
    if args.diffusion_cuda_fused_top_k_sample:
        cmd.append("--diffusion-cuda-fused-top-k-sample")
    if args.diffusion_cuda_parallel_full_softmax:
        cmd.append("--diffusion-cuda-parallel-full-softmax")
    if args.no_diffusion_cuda_fused_full_softmax:
        cmd.append("--no-diffusion-cuda-fused-full-softmax")
    if args.no_diffusion_cuda_fast_top_k:
        cmd.append("--no-diffusion-cuda-fast-top-k")
    if args.diffusion_cuda_mmq_max_x is not None:
        cmd.extend(["--diffusion-cuda-mmq-max-x", str(args.diffusion_cuda_mmq_max_x)])
    if args.diffusion_self_cond_top_k is not None:
        cmd.extend(["--diffusion-self-cond-top-k", str(args.diffusion_self_cond_top_k)])
    if args.diffusion_input_gpu_groups is not None:
        cmd.extend(["--diffusion-input-gpu-groups", str(args.diffusion_input_gpu_groups)])
    if args.diffusion_default_top_k is not None:
        cmd.extend(["--diffusion-default-top-k", str(args.diffusion_default_top_k)])
    if args.diffusion_force_top_k is not None:
        cmd.extend(["--diffusion-force-top-k", str(args.diffusion_force_top_k)])
    if args.top_k is not None:
        cmd.extend(["--top-k", str(args.top_k)])
    if args.top_k_start is not None:
        cmd.extend(["--top-k-start", str(args.top_k_start)])
    if args.top_k_end is not None:
        cmd.extend(["--top-k-end", str(args.top_k_end)])
    if args.top_k_tail_correction:
        cmd.append("--top-k-tail-correction")

    for extra in args.extra_server_arg:
        cmd.append(extra)

    return cmd


def build_request_body(args: argparse.Namespace, prompt: str) -> dict[str, Any]:
    body: dict[str, Any] = {
        "max_tokens": args.max_tokens,
        "seed": args.seed,
        "stream": False,
    }
    if args.request_diffusion_steps is not None:
        body["diffusion_steps"] = args.request_diffusion_steps
    if args.request_top_k is not None:
        body["top_k"] = args.request_top_k
    if args.request_top_k_start is not None:
        body["top_k_start"] = args.request_top_k_start
    if args.request_top_k_end is not None:
        body["top_k_end"] = args.request_top_k_end
    if args.request_top_k_tail_correction:
        body["top_k_tail_correction"] = True
    if args.ignore_eos:
        body["ignore_eos"] = True

    if args.endpoint == "chat":
        body["messages"] = [{"role": "user", "content": prompt}]
    else:
        body["prompt"] = prompt
    return body


def extract_text(response: dict[str, Any], endpoint: str) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    first = choices[0]
    if endpoint == "chat":
        message = first.get("message") or {}
        return str(message.get("content") or "")
    return str(first.get("text") or "")


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    wall_ms = [float(r["request_wall_ms"]) for r in runs]
    prompt_ms = []
    predicted_ms = []
    canvas_tps = []
    steps_per_second = []
    ms_per_step = []
    answer_tps = []
    denoise_steps = []
    canvas_tokens = []
    blocks = []
    answer_tokens = []

    for run in runs:
        timings = run.get("timings") or {}
        diffusion = timings.get("diffusion") or {}
        if "prompt_ms" in timings:
            prompt_ms.append(float(timings["prompt_ms"]))
        if "predicted_ms" in timings:
            predicted_ms.append(float(timings["predicted_ms"]))
        if "predicted_per_second" in timings:
            answer_tps.append(float(timings["predicted_per_second"]))
        if "canvas_tokens_per_second" in diffusion:
            canvas_tps.append(float(diffusion["canvas_tokens_per_second"]))
        if "steps_per_second" in diffusion:
            steps_per_second.append(float(diffusion["steps_per_second"]))
        if "ms_per_step" in diffusion:
            ms_per_step.append(float(diffusion["ms_per_step"]))
        if "n_steps" in diffusion:
            denoise_steps.append(float(diffusion["n_steps"]))
        if "canvas_tokens" in diffusion:
            canvas_tokens.append(float(diffusion["canvas_tokens"]))
        if "n_blocks" in diffusion:
            blocks.append(float(diffusion["n_blocks"]))
        if "predicted_n" in timings:
            answer_tokens.append(float(timings["predicted_n"]))

    denoising_steps_total = sum(denoise_steps)
    blocks_total = sum(blocks)
    return {
        "runs": len(runs),
        "request_wall_ms_avg": mean_or_none(wall_ms),
        "request_wall_ms_min": min(wall_ms) if wall_ms else None,
        "request_wall_ms_max": max(wall_ms) if wall_ms else None,
        "prompt_ms_avg": mean_or_none(prompt_ms),
        "predicted_ms_avg": mean_or_none(predicted_ms),
        "answer_tokens_per_second_avg": mean_or_none(answer_tps),
        "canvas_tokens_per_second_avg": mean_or_none(canvas_tps),
        "steps_per_second_avg": mean_or_none(steps_per_second),
        "ms_per_step_avg": mean_or_none(ms_per_step),
        "denoising_steps_total": denoising_steps_total,
        "denoising_steps_avg": denoising_steps_total / blocks_total if blocks_total > 0 else None,
        "canvas_tokens_avg": mean_or_none(canvas_tokens),
        "canvas_tokens_total": sum(canvas_tokens),
        "blocks_total": blocks_total,
        "blocks_avg": mean_or_none(blocks),
        "answer_tokens_avg": mean_or_none(answer_tokens),
    }


def prompt_summaries(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    prompts: dict[int, str] = {}
    for run in runs:
        prompt_index = int(run["prompt_index"])
        grouped.setdefault(prompt_index, []).append(run)
        prompts[prompt_index] = str(run["prompt"])

    rows = []
    for prompt_index in sorted(grouped):
        rows.append({
            "prompt_index": prompt_index,
            "prompt": prompts[prompt_index],
            "summary": summarize(grouped[prompt_index]),
        })
    return rows


def wait_until_ready(args: argparse.Namespace, proc: subprocess.Popen[str], err_log: Path) -> tuple[dict[str, Any], float]:
    url = f"http://{args.host}:{args.port}/props"
    start = time.perf_counter()
    deadline = start + args.startup_timeout
    last_error = ""
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"server exited before readiness with code {proc.returncode}\n"
                f"stderr tail:\n{tail_file(err_log)}"
            )
        try:
            props = http_json(url, timeout=2.0)
            ready_ms = (time.perf_counter() - start) * 1000.0
            return props, ready_ms
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            time.sleep(0.5)
    raise RuntimeError(f"server did not become ready within {args.startup_timeout}s: {last_error}")


def stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def run_requests(args: argparse.Namespace, prompts: list[str]) -> dict[str, Any]:
    args.log_dir.mkdir(parents=True, exist_ok=True)
    out_log = args.log_dir / "server.stdout.log"
    err_log = args.log_dir / "server.stderr.log"
    metrics_log = args.log_dir / "server.metrics.txt"

    cmd = build_server_command(args)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    stdout_f = out_log.open("w", encoding="utf-8")
    stderr_f = err_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=args.cwd,
        env=clean_env(),
        stdout=stdout_f,
        stderr=stderr_f,
        text=True,
        creationflags=creationflags,
    )

    try:
        props, ready_ms = wait_until_ready(args, proc, err_log)
        runs: list[dict[str, Any]] = []
        all_runs: list[dict[str, Any]] = []
        url = f"http://{args.host}:{args.port}/v1/{'chat/completions' if args.endpoint == 'chat' else 'completions'}"

        total = args.warmup + args.repeat
        for prompt_index, prompt in enumerate(prompts, start=1):
            print(f"prompt {prompt_index}/{len(prompts)}: {prompt_preview(prompt, 120)}")
            for i in range(total):
                keep = i >= args.warmup
                label = "run" if keep else "warmup"
                print(f"{label} {i + 1}/{total}...")
                body = build_request_body(args, prompt)
                start = time.perf_counter()
                response = http_json(url, payload=body, timeout=args.request_timeout)
                request_wall_ms = (time.perf_counter() - start) * 1000.0

                run = {
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "run": i + 1,
                    "kept": keep,
                    "request_wall_ms": request_wall_ms,
                    "text": extract_text(response, args.endpoint),
                    "usage": response.get("usage"),
                    "timings": response.get("timings"),
                    "response": response,
                }
                response_path = args.log_dir / f"server-p{prompt_index:02d}-run-{i + 1:02d}.response.json"
                response_path.write_text(json.dumps(run, indent=2), encoding="utf-8")
                run["response_log"] = str(response_path)
                all_runs.append(run)
                if keep:
                    runs.append(run)

        metrics_text = http_text(f"http://{args.host}:{args.port}/metrics", timeout=10.0)
        metrics_log.write_text(metrics_text, encoding="utf-8")

        return {
            "kind": "diffusion-gemma-server",
            "command": cmd,
            "ready_ms": ready_ms,
            "prompts": prompts,
            "props": props,
            "summary": summarize(runs),
            "prompt_summaries": prompt_summaries(runs),
            "runs": runs,
            "all_runs": all_runs,
            "metrics": parse_metrics(metrics_text),
            "logs": {
                "stdout": str(out_log),
                "stderr": str(err_log),
                "metrics": str(metrics_log),
            },
        }
    finally:
        stop_server(proc)
        stdout_f.close()
        stderr_f.close()


def print_summary(result: dict[str, Any]) -> None:
    summary = result["summary"]
    print("\nServer diffusion benchmark")
    print("--------------------------")
    print(f"ready ms: {result['ready_ms']:.2f}")
    print(f"runs kept: {summary['runs']}")
    print(
        "request wall ms avg/min/max: "
        f"{summary['request_wall_ms_avg']:.2f} / "
        f"{summary['request_wall_ms_min']:.2f} / "
        f"{summary['request_wall_ms_max']:.2f}"
    )
    if summary["predicted_ms_avg"] is not None:
        print(f"predicted ms avg: {summary['predicted_ms_avg']:.3f}")
    if summary["canvas_tokens_per_second_avg"] is not None:
        print(f"canvas tok/s avg: {summary['canvas_tokens_per_second_avg']:.3f}")
    if summary["steps_per_second_avg"] is not None:
        print(f"steps/s avg: {summary['steps_per_second_avg']:.3f}")
    if summary["ms_per_step_avg"] is not None:
        print(f"ms/step avg: {summary['ms_per_step_avg']:.3f}")
    if summary["denoising_steps_avg"] is not None:
        print(f"mean denoising steps/block: {summary['denoising_steps_avg']:.3f}")

    last = result["runs"][-1]
    timings = last.get("timings") or {}
    diffusion = timings.get("diffusion") or {}
    if diffusion:
        print(
            "last run: "
            f"{diffusion.get('n_blocks')} block(s), "
            f"{diffusion.get('n_steps')} steps, "
            f"{diffusion.get('canvas_tokens')} canvas tokens, "
            f"{timings.get('predicted_n')} answer tokens"
        )
    print(f"last text: {last.get('text')!r}")
    print(f"logs: {result['logs']['stderr']}, {result['logs']['metrics']}")


def write_report(args: argparse.Namespace, result: dict[str, Any]) -> None:
    summary = result["summary"]
    prompt_rows = result["prompt_summaries"]
    runs = result["all_runs"]
    request_steps = args.request_diffusion_steps if args.request_diffusion_steps is not None else "server default"

    lines = [
        "# Diffusion Gemma Server Benchmark Report",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Binary: `{args.binary}`",
        f"Model: `{args.model}`",
        f"Endpoint: `{args.endpoint}`",
        f"Prompts: {len(result['prompts'])}",
        f"Warmup per prompt: {args.warmup}",
        f"Runs per prompt: {args.repeat}",
        f"Max output tokens: {args.max_tokens}",
        f"Configured server diffusion steps: {args.diffusion_steps}",
        f"Request diffusion steps: {request_steps}",
        f"Server ready ms: {fmt_num(result['ready_ms'])}",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Kept runs | {summary['runs']} |",
        f"| Canvas token throughput avg, tok/s | {fmt_num(summary['canvas_tokens_per_second_avg'])} |",
        f"| Per-step time avg, ms/step | {fmt_num(summary['ms_per_step_avg'])} |",
        f"| Total denoising steps | {fmt_num(summary['denoising_steps_total'], 0)} |",
        f"| Mean denoising steps/block | {fmt_num(summary['denoising_steps_avg'])} |",
        f"| Canvas tokens avg | {fmt_num(summary['canvas_tokens_avg'])} |",
        f"| Canvas tokens total | {fmt_num(summary['canvas_tokens_total'], 0)} |",
        f"| Blocks total | {fmt_num(summary['blocks_total'], 0)} |",
        f"| Blocks avg | {fmt_num(summary['blocks_avg'])} |",
        f"| Request wall ms avg | {fmt_num(summary['request_wall_ms_avg'])} |",
        "",
        "## Prompt Summary",
        "",
        "| Prompt | Runs | Canvas tok/s avg | ms/step avg | Mean denoising steps/block | Canvas tokens avg | Blocks avg |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in prompt_rows:
        prompt_summary = row["summary"]
        lines.append(
            f"| {row['prompt_index']}. {prompt_preview(row['prompt'])} "
            f"| {prompt_summary['runs']} "
            f"| {fmt_num(prompt_summary['canvas_tokens_per_second_avg'])} "
            f"| {fmt_num(prompt_summary['ms_per_step_avg'])} "
            f"| {fmt_num(prompt_summary['denoising_steps_avg'])} "
            f"| {fmt_num(prompt_summary['canvas_tokens_avg'])} "
            f"| {fmt_num(prompt_summary['blocks_avg'])} |"
        )

    lines.extend([
        "",
        "## All Runs",
        "",
        "| Prompt | Run | Kept | Request wall ms | Canvas tok/s | ms/step | Denoising steps | Canvas tokens | Blocks | Answer tokens |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for run in runs:
        timings = run.get("timings") or {}
        diffusion = timings.get("diffusion") or {}
        lines.append(
            f"| {run['prompt_index']}. {prompt_preview(str(run['prompt']), 60)} "
            f"| {run['run']} "
            f"| {'yes' if run.get('kept') else 'warmup'} "
            f"| {fmt_num(run.get('request_wall_ms'))} "
            f"| {fmt_num(diffusion.get('canvas_tokens_per_second'))} "
            f"| {fmt_num(diffusion.get('ms_per_step'))} "
            f"| {fmt_num(diffusion.get('n_steps'), 0)} "
            f"| {fmt_num(diffusion.get('canvas_tokens'), 0)} "
            f"| {fmt_num(diffusion.get('n_blocks'), 0)} "
            f"| {fmt_num(timings.get('predicted_n'), 0)} |"
        )

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outputs_jsonl(args: argparse.Namespace, result: dict[str, Any]) -> None:
    args.outputs_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.outputs_jsonl.open("w", encoding="utf-8") as f:
        for run in result["all_runs"]:
            record = {
                "prompt_index": run["prompt_index"],
                "prompt": run["prompt"],
                "run": run["run"],
                "kept": run["kept"],
                "text": run.get("text"),
                "usage": run.get("usage"),
                "timings": run.get("timings"),
                "request_wall_ms": run.get("request_wall_ms"),
                "response_log": run.get("response_log"),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark llama-diffusion-gemma-server and summarize performance.")
    parser.add_argument("--binary", required=True, type=Path, help="Path to llama-diffusion-gemma-server.")
    parser.add_argument("--model", required=True, type=Path, help="Path to the GGUF model.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18081)
    parser.add_argument("--endpoint", choices=["chat", "completion"], default="chat")
    parser.add_argument("--prompt", default="Hello")
    parser.add_argument("--prompt-file", type=Path, default=None, help="Path to a text file with one prompt per non-empty line.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--ctx-size", type=int, default=8096)
    parser.add_argument("--n-gpu-layers", type=int, default=999)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--diffusion-steps", type=int, default=48)
    parser.add_argument("--request-diffusion-steps", type=int, default=None)
    parser.add_argument("--log-verbosity", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--output-dir", type=Path, default=None, help="Output root directory. Defaults to the current directory.")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument("--outputs-jsonl", type=Path, default=None)
    parser.add_argument("--cwd", type=Path, default=None)

    parser.add_argument("--no-diffusion-gpu-sampling", action="store_true")
    parser.add_argument("--no-diffusion-device-selfcond", action="store_true")
    parser.add_argument("--no-diffusion-device-denoise-loop", action="store_true")
    parser.add_argument("--diffusion-pin-host-outputs", action="store_true")
    parser.add_argument("--diffusion-fused-self-cond-embd", action="store_true")
    parser.add_argument("--diffusion-fuse-final-softcap", action="store_true")
    parser.add_argument("--diffusion-cuda-direct-self-cond", action="store_true")
    parser.add_argument("--diffusion-cuda-final-tokens-on-stop", action="store_true")
    parser.add_argument("--diffusion-cuda-fused-top-k-sample", action="store_true")
    parser.add_argument("--diffusion-cuda-parallel-full-softmax", action="store_true")
    parser.add_argument("--no-diffusion-cuda-fused-full-softmax", action="store_true")
    parser.add_argument("--no-diffusion-cuda-fast-top-k", action="store_true")
    parser.add_argument("--diffusion-cuda-mmq-max-x", type=int, default=64)
    parser.add_argument("--diffusion-self-cond-top-k", type=int, default=None)
    parser.add_argument("--diffusion-input-gpu-groups", type=int, default=None)
    parser.add_argument("--diffusion-default-top-k", type=int, default=None)
    parser.add_argument("--diffusion-force-top-k", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-k-start", type=int, default=None)
    parser.add_argument("--top-k-end", type=int, default=None)
    parser.add_argument("--top-k-tail-correction", action="store_true")

    parser.add_argument("--request-top-k", type=int, default=None)
    parser.add_argument("--request-top-k-start", type=int, default=None)
    parser.add_argument("--request-top-k-end", type=int, default=None)
    parser.add_argument("--request-top-k-tail-correction", action="store_true")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--extra-server-arg", action="append", default=[], help="Extra server arg to append; repeat as needed.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repeat < 1:
        print("error: --repeat must be at least 1", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("error: --warmup must be non-negative", file=sys.stderr)
        return 2

    args.binary = args.binary.expanduser()
    args.model = args.model.expanduser()
    args.prompt_file = args.prompt_file.expanduser() if args.prompt_file else None
    args.cwd = args.cwd.expanduser() if args.cwd else None
    args.output_dir = args.output_dir.expanduser() if args.output_dir else Path.cwd()
    args.log_dir = args.log_dir.expanduser() if args.log_dir else args.output_dir / "diffusion-server"
    args.report_out = args.report_out.expanduser() if args.report_out else args.log_dir / "report.md"
    args.outputs_jsonl = args.outputs_jsonl.expanduser() if args.outputs_jsonl else args.log_dir / "outputs.jsonl"

    if not args.binary.exists():
        print(f"error: binary not found: {args.binary}", file=sys.stderr)
        return 2
    if not args.model.exists():
        print(f"error: model not found: {args.model}", file=sys.stderr)
        return 2
    if args.prompt_file is not None and not args.prompt_file.exists():
        print(f"error: prompt file not found: {args.prompt_file}", file=sys.stderr)
        return 2
    try:
        prompts = load_prompts(args.prompt, args.prompt_file)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(f"binary: {args.binary}")
    print(f"model: {args.model}")
    print(f"prompts: {len(prompts)}")
    print(f"output dir: {args.output_dir}")
    print(f"log dir: {args.log_dir}")
    print(f"server command: {quote_cmd(build_server_command(args))}")

    result = run_requests(args, prompts)
    result["report"] = str(args.report_out)
    result["outputs_jsonl"] = str(args.outputs_jsonl)
    write_report(args, result)
    write_outputs_jsonl(args, result)
    print(f"report: {args.report_out}")
    print(f"outputs: {args.outputs_jsonl}")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"json: {args.json_out}")

    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
