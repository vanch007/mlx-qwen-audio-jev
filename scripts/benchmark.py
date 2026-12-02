"""Clean Apple M3 Max isolated-subprocess benchmark suite for mlx-qwen-audio-jev."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time


def get_phys_footprint_bytes() -> int:
    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")

    class TaskVMInfo(ctypes.Structure):
        _fields_ = [
            ("virtual_size", ctypes.c_uint64),
            ("region_count", ctypes.c_int32),
            ("page_size", ctypes.c_int32),
            ("resident_size", ctypes.c_uint64),
            ("resident_size_peak", ctypes.c_uint64),
            ("device", ctypes.c_uint64),
            ("device_peak", ctypes.c_uint64),
            ("internal", ctypes.c_uint64),
            ("internal_peak", ctypes.c_uint64),
            ("external", ctypes.c_uint64),
            ("external_peak", ctypes.c_uint64),
            ("reusable", ctypes.c_uint64),
            ("reusable_peak", ctypes.c_uint64),
            ("purgeable_volatile_pmap", ctypes.c_uint64),
            ("purgeable_volatile_resident", ctypes.c_uint64),
            ("purgeable_volatile_virtual", ctypes.c_uint64),
            ("compressed", ctypes.c_uint64),
            ("compressed_peak", ctypes.c_uint64),
            ("compressed_lifetime", ctypes.c_uint64),
            ("phys_footprint", ctypes.c_uint64),
        ]

    info = TaskVMInfo()
    count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
    kr = libc.task_info(libc.mach_task_self(), 22, ctypes.byref(info), ctypes.byref(count))
    return int(info.phys_footprint) if kr == 0 else 0


def dir_size_bytes(path: Path) -> int:
    resolved = path.expanduser().resolve()
    return sum(f.stat().st_size for f in resolved.rglob("*") if f.is_file())


def _summarize(samples_ms: list[float]) -> dict[str, float]:
    return {
        "n": len(samples_ms),
        "median_ms": round(statistics.median(samples_ms), 3),
        "mean_ms": round(statistics.mean(samples_ms), 3),
        "min_ms": round(min(samples_ms), 3),
        "max_ms": round(max(samples_ms), 3),
    }


def _run_mlx_worker(model_path: str, examples_dir: str, *, is_34b: bool = False) -> dict:
    import mlx.core as mx
    from mlx_qwen_audio_jev import JevModel
    from mlx_qwen_audio_jev.audio import load_audio

    ex = Path(examples_dir)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    runner = JevModel(model_path, local_files_only=True)
    cold_load_s = time.perf_counter() - t0

    requests = {
        name: json.loads((ex / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("choice", "noul", "score")
    }
    if not is_34b:
        requests["streaming_vad"] = json.loads((ex / "streaming_vad.json").read_text(encoding="utf-8"))

    # Warmup
    for name, req in requests.items():
        _ = runner.infer(req, base_dir=ex)

    n_iters = 3 if is_34b else 7
    timings: dict[str, dict[str, float]] = {}
    outputs: dict[str, dict] = {}
    for name, req in requests.items():
        lat = []
        last_res = None
        for _ in range(n_iters):
            t_s = time.perf_counter()
            last_res = runner.infer(req, base_dir=ex)
            lat.append((time.perf_counter() - t_s) * 1000.0)
        timings[name] = _summarize(lat)
        outputs[name] = last_res

    # Resident incremental KV+SSM streaming benchmark for Tiny
    if not is_34b:
        wav = load_audio(ex / "audios" / "noul-reference.wav")
        n_chunks = min(10, wav.size // 2560)
        # Warmup one session
        ws = runner.streaming_session(task="noul", question="Is human speech active now?", use_kv_cache=True)
        for i in range(n_chunks):
            ws.push(wav[i * 2560 : (i + 1) * 2560])

        sess = runner.streaming_session(task="noul", question="Is human speech active now?", use_kv_cache=True)
        chunk_lat = []
        for i in range(n_chunks):
            chunk = wav[i * 2560 : (i + 1) * 2560]
            t_s = time.perf_counter()
            _ = sess.push(chunk)
            chunk_lat.append((time.perf_counter() - t_s) * 1000.0)
        timings["streaming_session_per_chunk_160ms"] = _summarize(chunk_lat)

    peak_mlx_bytes = int(mx.get_peak_memory())
    phys_bytes = get_phys_footprint_bytes()
    ru_maxrss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    return {
        "backend": "mlx",
        "model_path": model_path,
        "checkpoint_disk_gib": round(dir_size_bytes(Path(model_path)) / 1024**3, 3),
        "cold_load_s": round(cold_load_s, 3),
        "latencies": timings,
        "mlx_peak_memory_gib": round(peak_mlx_bytes / 1024**3, 3),
        "phys_footprint_gib": round(phys_bytes / 1024**3, 3),
        "ru_maxrss_gib": round(ru_maxrss_bytes / 1024**3, 3),
        "sample_outputs": {
            k: (v["answers"] if "answers" in v else {"steps": len(v["steps"]), "last_step": v["steps"][-1]})
            for k, v in outputs.items()
        },
    }


def _run_pt_worker(model_path: str, examples_dir: str, upstream_repo: str, device: str) -> dict:
    sys.path.insert(0, str(Path(upstream_repo) / "src"))
    import torch
    from qwen_audio_jev.protocol import normalize_request, bundle_for, response_for, stream_response_for
    from qwen_audio_jev.hf.modeling_jev import JevForAudioDecision
    from qwen_audio_jev.hf.processing_jev import JevProcessor
    from qwen_audio_jev.hf.streaming_jev import streaming_inputs, probabilities_for

    ex = Path(examples_dir)
    t0 = time.perf_counter()
    proc = JevProcessor.from_pretrained(model_path)
    model = JevForAudioDecision.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": "cpu"}
    )
    if device == "mps":
        model = model.to("mps")
    cold_load_s = time.perf_counter() - t0

    def sync():
        if device == "mps":
            torch.mps.synchronize()

    requests = {
        name: normalize_request(json.loads((ex / f"{name}.json").read_text()), base_dir=ex)
        for name in ("choice", "noul", "score", "streaming_vad")
    }

    def infer_one(name: str, req: dict):
        bundle = bundle_for(req)
        bundle["checkpoint"] = {"variant": "qwen-audio-3.1-jev-tiny"}
        if name == "streaming_vad":
            inputs, samples = streaming_inputs(proc, req, pad_final_chunk=True)
            with torch.inference_mode():
                out = model(**inputs.to(device))
            sync()
            probs = probabilities_for(out, req["task"], 2, streaming=True)
            return stream_response_for(bundle, probs, samples)
        inputs = proc(req)
        with torch.inference_mode():
            out = model(**inputs.to(device))
        sync()
        qid = bundle["question_id"]
        cnt = len(bundle["request"]["questions"][qid]["criteria"])
        probs = probabilities_for(out, req["task"], cnt, streaming=False)
        return response_for(bundle, probs)

    # Warmup
    for name, req in requests.items():
        _ = infer_one(name, req)

    n_iters = 2 if device == "cpu" else 5
    timings: dict[str, dict[str, float]] = {}
    for name, req in requests.items():
        lat = []
        for _ in range(n_iters):
            t_s = time.perf_counter()
            _ = infer_one(name, req)
            lat.append((time.perf_counter() - t_s) * 1000.0)
        timings[name] = _summarize(lat)

    phys_bytes = get_phys_footprint_bytes()
    ru_maxrss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "backend": f"pytorch_{device}",
        "model_path": model_path,
        "cold_load_s": round(cold_load_s, 3),
        "latencies": timings,
        "phys_footprint_gib": round(phys_bytes / 1024**3, 3),
        "ru_maxrss_gib": round(ru_maxrss_bytes / 1024**3, 3),
    }


def _pmset_therm() -> str:
    res = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, check=False)
    return res.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--examples-dir", default=None)
    parser.add_argument("--upstream-repo", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--is-34b", action="store_true")
    parser.add_argument("--pt-python", default=None)
    parser.add_argument("--tiny-hf", default=None)
    _repo_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--tiny-bf16", default=str(_repo_root / "converted" / "Jev-Tiny-bf16"))
    parser.add_argument("--tiny-8bit", default=str(_repo_root / "converted" / "Jev-Tiny-8bit"))
    parser.add_argument("--jev-34b", default=str(_repo_root / "converted" / "Jev-34.8B-4bit"))
    parser.add_argument("--output", type=Path, default=_repo_root / "benchmarks" / "results.json")
    parser.add_argument("--pt-ref-bf16", type=Path, default=None)
    parser.add_argument("--pt-ref-fp32-static", type=Path, default=None)
    parser.add_argument("--pt-ref-fp32-stream", type=Path, default=None)
    parser.add_argument("--audio-34b-parity", type=Path, default=_repo_root / "benchmarks" / "audio_34b_parity.json")
    args = parser.parse_args(argv)

    if args.worker == "mlx":
        print(json.dumps(_run_mlx_worker(args.model_path, args.examples_dir, is_34b=args.is_34b)))
        return 0
    if args.worker == "pt":
        print(json.dumps(_run_pt_worker(args.model_path, args.examples_dir, args.upstream_repo, args.device)))
        return 0

    # Orchestrator mode
    if not args.examples_dir or not args.upstream_repo or not args.pt_python or not args.tiny_hf:
        parser.error("Provide --examples-dir, --upstream-repo, --pt-python, --tiny-hf")

    therm_before = _pmset_therm()
    script_path = Path(__file__).resolve()
    mlx_py = sys.executable

    def run_sub(py: str, extra: list[str]) -> dict:
        cmd = [py, str(script_path), *extra]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout.strip().splitlines()[-1])

    results: dict = {
        "hardware": {
            "chip": subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(),
            "memory_gib": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // 1024**3,
        },
        "thermal_before": therm_before,
        "runs": {},
    }

    print("Running Jev-Tiny PyTorch CPU...", flush=True)
    results["runs"]["tiny_pytorch_cpu"] = run_sub(
        args.pt_python,
        ["--worker", "pt", "--model-path", args.tiny_hf, "--examples-dir", args.examples_dir, "--upstream-repo", args.upstream_repo, "--device", "cpu"],
    )
    print("Running Jev-Tiny PyTorch MPS...", flush=True)
    results["runs"]["tiny_pytorch_mps"] = run_sub(
        args.pt_python,
        ["--worker", "pt", "--model-path", args.tiny_hf, "--examples-dir", args.examples_dir, "--upstream-repo", args.upstream_repo, "--device", "mps"],
    )
    print("Running Jev-Tiny MLX BF16...", flush=True)
    results["runs"]["tiny_mlx_bf16"] = run_sub(
        mlx_py,
        ["--worker", "mlx", "--model-path", args.tiny_bf16, "--examples-dir", args.examples_dir],
    )
    print("Running Jev-Tiny MLX 8-bit...", flush=True)
    results["runs"]["tiny_mlx_8bit"] = run_sub(
        mlx_py,
        ["--worker", "mlx", "--model-path", args.tiny_8bit, "--examples-dir", args.examples_dir],
    )
    if Path(args.jev_34b).exists():
        print("Running Jev 34.8B MLX 4-bit...", flush=True)
        results["runs"]["jev_34b_mlx_4bit"] = run_sub(
            mlx_py,
            ["--worker", "mlx", "--model-path", args.jev_34b, "--examples-dir", args.examples_dir, "--is-34b"],
        )

    # Include verified parity metrics
    parity: dict = {}
    if args.pt_ref_bf16 and args.pt_ref_bf16.is_file():
        parity_script = str(script_path.parent / "parity_check.py")
        for tag, mpath in (("tiny_mlx_bf16_vs_pt_mps_bf16", args.tiny_bf16), ("tiny_mlx_8bit_vs_pt_mps_bf16", args.tiny_8bit)):
            p = subprocess.run(
                [mlx_py, parity_script, "--model", mpath, "--pt-ref", str(args.pt_ref_bf16), "--examples-dir", args.examples_dir],
                capture_output=True, text=True, check=True,
            )
            parity[tag] = json.loads(p.stdout)
    if args.audio_34b_parity and args.audio_34b_parity.is_file():
        parity["audio_encoder_34b_vs_pt"] = json.loads(args.audio_34b_parity.read_text(encoding="utf-8"))
    if parity:
        results["parity"] = parity

    results["thermal_after"] = _pmset_therm()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved benchmarks to", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
