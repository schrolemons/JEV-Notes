"""Run the released decision artifact with BF16 backbone and FP32 head on one GPU.

The local adapter only changes weight placement and, if requested, kernel selection.
DecisionEngine constructs the input, applies the head and formats all three answer types.
"""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch


SOURCE_REVISION = "0a651ed670ce38ff9908285b4396d3b8d5eabe29"
WEIGHT_REVISION = "c02e46226549a64cc814716ad3b8e658ed977330"
SOURCE_PYTHON_SHA256 = "3ba9a61c9383fed5fd5a3a55c6bf4ab4ecf6a4bc5d7159ade468ddea33aee333"
WEIGHT_MANIFEST_SHA256 = "79f443bcb68bafca280ecf9be42b57cabb209b59a5cb404540c5e7f9d2574f83"
HERE = Path(__file__).resolve().parent


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def python_source_digest(src):
    digest = hashlib.sha256()
    for file in sorted(src.rglob("*.py"), key=lambda f: f.relative_to(src).as_posix()):
        relative = file.relative_to(src).as_posix().encode("utf-8")
        normalized = file.read_bytes().replace(b"\r\n", b"\n")
        digest.update(relative + b"\0" + normalized + b"\0")
    return digest.hexdigest()


def compare_executions(engine, body, original, record, destination, torch):
    if "route" not in body.get("questions", {}) or body["questions"]["route"]["type"] != "choice":
        raise ValueError("--comparison requires a Choice question named route.")
    reversed_body = deepcopy(body)
    options = body["questions"]["route"]["criteria"]
    reversed_body["questions"]["route"]["criteria"] = dict(reversed(list(options.items())))
    results = {f"{engine.execution_mode}_original": original}
    comparison = {
        "environment": {k: v for k, v in record.items() if k not in {"input", "output"}},
        "original_input": body, "reordered_input": reversed_body, "results": results,
    }
    for mode in ("expanded", "shared_prefix"):
        engine.execution_mode = mode
        for label, item in (("original", body), ("reordered", reversed_body)):
            key = f"{mode}_{label}"
            if key not in results:
                print(f"Comparing {key}", flush=True)
                results[key] = engine.predict(item)
                torch.cuda.synchronize()
            write_json(destination, comparison)

    def by_semantic_key(result):
        values = {}
        for name, answer in result["answers"].items():
            if answer["type"] == "noul":
                values[name] = {"true": answer["noul"]}
            else:
                values[name] = answer["probabilities"]
        return values

    pairs = [
        ("order_expanded", "expanded_original", "expanded_reordered"),
        ("order_shared_prefix", "shared_prefix_original", "shared_prefix_reordered"),
        ("execution_original", "expanded_original", "shared_prefix_original"),
        ("execution_reordered", "expanded_reordered", "shared_prefix_reordered"),
    ]
    comparison["max_abs_probability_difference_by_question"] = {}
    for label, first, second in pairs:
        p, q = by_semantic_key(results[first]), by_semantic_key(results[second])
        comparison["max_abs_probability_difference_by_question"][label] = {
            name: max(abs(value - q[name][key]) for key, value in observations.items())
            for name, observations in p.items()
        }
    write_json(destination, comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--input", type=Path, default=HERE / "decision.json")
    parser.add_argument("--output", type=Path, default=HERE / "output.json")
    parser.add_argument("--comparison", type=Path, help="Run both execution modes and reverse the route choices on the same loaded model.")
    parser.add_argument("--execution", choices=["expanded", "shared_prefix"], default="expanded")
    parser.add_argument("--kernels", choices=["torch", "fla"], default="torch")
    parser.add_argument("--gpu-layers", type=int, default=8, help="First decoder layers permanently resident on GPU.")
    parser.add_argument("--microbatch", type=int, default=3)
    parser.add_argument("--verify-hashes", action="store_true", help="SHA-256 all artifact files against the release manifest.")
    args = parser.parse_args()
    artifact = args.artifact.resolve()
    if not (args.source / "src/openjev/runtime/engine.py").is_file():
        parser.error("--source must contain the OpenJev source tree")
    if python_source_digest(args.source / "src") != SOURCE_PYTHON_SHA256:
        parser.error("Source files differ from the pinned OpenJev revision.")
    manifest_digest = hashlib.sha256((artifact / "manifest.json").read_bytes()).hexdigest()
    if manifest_digest != WEIGHT_MANIFEST_SHA256:
        parser.error("Artifact manifest differs from the pinned weight revision.")
    sys.path.insert(0, str(args.source.resolve() / "src"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from openjev.artifacts import load_manifest
    from openjev.models.qwen35.adapter import Qwen35Adapter
    from openjev.runtime.engine import DecisionEngine
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("This procedure needs a CUDA GPU with BF16 support.")
    if args.microbatch < 1:
        parser.error("--microbatch must be positive")
    manifest = load_manifest(artifact, verify_hashes=args.verify_hashes)
    config = json.loads((artifact / "backbone/config.json").read_text(encoding="utf-8"))
    n_layers = config["num_hidden_layers"]
    if not 0 <= args.gpu_layers <= n_layers:
        parser.error(f"--gpu-layers must be between 0 and {n_layers}")

    device_map = {"embed_tokens": "disk", "norm": 0, "rotary_emb": 0}
    device_map.update({f"layers.{i}": 0 if i < args.gpu_layers else "disk" for i in range(n_layers)})

    def build_adapter(cls, path, *, device, dtype, attn_implementation="sdpa", recurrent_cache_dtype="native"):
        backbone = qwen.Qwen3_5TextModel.from_pretrained(
            Path(path) / "backbone",
            dtype=getattr(torch, dtype) if isinstance(dtype, str) else dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            local_files_only=True,
        )
        return cls(backbone, recurrent_cache_dtype=recurrent_cache_dtype)

    body = json.loads(args.input.read_text(encoding="utf-8-sig"))
    torch.cuda.reset_peak_memory_stats()
    free_gpu_bytes, total_gpu_bytes = torch.cuda.mem_get_info()
    started = time.perf_counter()
    with ExitStack() as overrides:
        overrides.enter_context(patch.object(Qwen35Adapter, "from_prepared", classmethod(build_adapter)))
        if args.kernels == "torch":
            # Make the fallback explicit even on machines that have FLA installed.
            for name in ("chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule",
                         "FusedRMSNormGated", "causal_conv1d_fn", "causal_conv1d_update"):
                overrides.enter_context(patch.object(qwen, name, None))
            overrides.enter_context(patch("openjev.models.qwen35.kernels.configure_upstream_fla", return_value=None))
        engine = DecisionEngine(
            artifact, device="cuda:0", dtype="bfloat16",
            branch_microbatch_size=args.microbatch, execution_mode=args.execution,
        )
        torch.cuda.synchronize()
        load_seconds = time.perf_counter() - started
        print(f"Model loaded in {load_seconds:.2f}s. Running {len(body['questions'])} questions.", flush=True)
        prediction_started = time.perf_counter()
        result = engine.predict(body)
        torch.cuda.synchronize()
        predict_seconds = time.perf_counter() - prediction_started

    record = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": SOURCE_REVISION,
        "weights": f"shenjunhao/OpenJev-4B@{WEIGHT_REVISION}",
        "manifest_sha256": manifest_digest,
        "weight_hashes_checked_this_run": args.verify_hashes,
        "artifact_manifest_weights": {k: v for k, v in manifest["files"].items() if k.endswith(".safetensors")},
        "calibration_json": json.loads((artifact / "calibration.json").read_text(encoding="utf-8")),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "cuda_build": torch.version.cuda,
        "transformers": version("transformers"), "accelerate": version("accelerate"),
        "device": torch.cuda.get_device_name(), "total_gpu_MiB": round(total_gpu_bytes / 2**20),
        "free_gpu_MiB_before_loading": round(free_gpu_bytes / 2**20),
        "resident_decoder_layers": args.gpu_layers, "total_decoder_layers": n_layers,
        "placement": "accelerate disk-to-GPU offload; embedding offloaded; no weight quantization",
        "backbone_dtype": "bfloat16", "head_dtype": str(next(engine.model.head.parameters()).dtype),
        "delta_kernel": args.kernels, "branch_microbatch_size": args.microbatch,
        "load_seconds_after_manifest_check": load_seconds, "synchronized_predict_seconds": predict_seconds,
        "peak_pytorch_GPU_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "input": body, "output": result,
    }
    linear_attn = next(layer.linear_attn for layer in engine.model.adapter.backbone.layers if hasattr(layer, "linear_attn"))
    delta = linear_attn.chunk_gated_delta_rule
    record["resolved_chunk_delta_function"] = f"{delta.__module__}.{delta.__name__}"
    if args.kernels == "fla":
        record["fla_core"] = version("fla-core")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, record)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.comparison:
        args.comparison.parent.mkdir(parents=True, exist_ok=True)
        compare_executions(engine, body, result, record, args.comparison, torch)


if __name__ == "__main__":
    main()
