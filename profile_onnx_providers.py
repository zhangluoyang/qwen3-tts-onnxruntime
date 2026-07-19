from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

from src.tokenizer_decode_aux import build_tokenizer_decode_aux_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile the actual CPU/CUDA node assignment of the optimized ONNX models."
    )
    parser.add_argument("--onnx-dir", type=Path, default=Path("onnx_fp16"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/onnx_profiles"))
    parser.add_argument("--model", choices=("all", "talker", "tokenizer"), default="all")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--talker-past-len", type=int, default=8)
    parser.add_argument("--tokenizer-code-len", type=int, default=80)
    parser.add_argument("--tokenizer-context-frames", type=int, default=5)
    parser.add_argument("--show-cpu-nodes", action="store_true")
    return parser.parse_args()


def preload_cuda_libraries() -> None:
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(cuda=True, cudnn=True, msvc=True, directory="")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            "CUDAExecutionProvider is unavailable; provider proportions cannot be measured correctly."
        )


def numpy_dtype(type_name: str) -> np.dtype:
    mapping = {
        "tensor(float16)": np.dtype(np.float16),
        "tensor(float)": np.dtype(np.float32),
        "tensor(int64)": np.dtype(np.int64),
    }
    try:
        return mapping[type_name]
    except KeyError as exc:
        raise TypeError(f"unsupported ONNX input type: {type_name}") from exc


def build_talker_feed(session: ort.InferenceSession, past_len: int) -> dict[str, np.ndarray]:
    if past_len < 0:
        raise ValueError("--talker-past-len must be non-negative")
    seq_len = 1
    full_len = past_len + seq_len
    metas = {item.name: item for item in session.get_inputs()}
    float_dtype = numpy_dtype(metas["inputs_embeds"].type)
    rng = np.random.default_rng(20260719)
    feed: dict[str, np.ndarray] = {
        "inputs_embeds": np.ascontiguousarray(
            rng.standard_normal((1, seq_len, 2048)).astype(float_dtype)
        ),
        "attention_mask": np.zeros((1, 1, seq_len, full_len), dtype=float_dtype),
        "cache_position": np.arange(past_len, full_len, dtype=np.int64),
    }
    for layer in range(28):
        shape = (1, 8, past_len, 128)
        feed[f"past_key_{layer}"] = np.zeros(shape, dtype=float_dtype)
        feed[f"past_value_{layer}"] = np.zeros(shape, dtype=float_dtype)
    return feed


def build_tokenizer_feed(
    session: ort.InferenceSession,
    code_len: int,
    context_frames: int,
) -> dict[str, np.ndarray]:
    if code_len <= 0:
        raise ValueError("--tokenizer-code-len must be positive")
    if context_frames < 0 or context_frames >= code_len:
        raise ValueError("--tokenizer-context-frames must satisfy 0 <= context < code_len")
    metas = {item.name: item for item in session.get_inputs()}
    aux_dtype = numpy_dtype(metas["attention_mask"].type)
    rng = np.random.default_rng(20260719)
    feed = {
        "audio_codes": rng.integers(0, 1024, size=(1, code_len, 16), dtype=np.int64),
        "context_frames": np.asarray(context_frames, dtype=np.int64),
    }
    feed.update(build_tokenizer_decode_aux_inputs(code_len, dtype=aux_dtype))
    return feed


def create_profile_session(model_path: Path, device_id: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(Path(tempfile.gettempdir()) / f"ort_{model_path.stem}")
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=[
            ("CUDAExecutionProvider", {"device_id": int(device_id)}),
            "CPUExecutionProvider",
        ],
    )
    if not session.get_providers() or session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            f"CUDAExecutionProvider failed to initialize for {model_path}; "
            f"active providers={session.get_providers()}"
        )
    return session


def run_with_io_binding(session: ort.InferenceSession, feed: dict[str, np.ndarray], device_id: int) -> None:
    binding = session.io_binding()
    for name, value in feed.items():
        value = np.asarray(value)
        binding.bind_cpu_input(name, value if value.ndim == 0 else np.ascontiguousarray(value))
    for output in session.get_outputs():
        binding.bind_output(output.name, device_type="cuda", device_id=int(device_id))
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()


def move_profile(session: ort.InferenceSession, destination: Path) -> Path:
    generated = Path(session.end_profiling())
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    generated.replace(destination)
    return destination


def summarize_profile(model_path: Path, profile_path: Path, show_cpu_nodes: bool) -> None:
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    node_events = [
        event
        for event in events
        if event.get("cat") == "Node" and event.get("args", {}).get("provider")
    ]
    if not node_events:
        raise RuntimeError(f"no provider-assigned node events found in {profile_path}")

    provider_counts = Counter(event["args"]["provider"] for event in node_events)
    provider_durations = Counter(
        {
            provider: sum(
                float(event.get("dur", 0.0))
                for event in node_events
                if event["args"]["provider"] == provider
            )
            for provider in provider_counts
        }
    )
    total_nodes = sum(provider_counts.values())
    total_duration = sum(provider_durations.values())
    raw_nodes = len(onnx.load(model_path, load_external_data=False).graph.node)

    print(f"\n[{model_path.name}]")
    print(f"profile_json={profile_path}")
    print(f"raw_onnx_nodes={raw_nodes}")
    print(f"executed_optimized_nodes={total_nodes}")
    for provider in ("CUDAExecutionProvider", "CPUExecutionProvider"):
        count = provider_counts.get(provider, 0)
        duration = provider_durations.get(provider, 0.0)
        count_ratio = 100.0 * count / total_nodes
        duration_ratio = 100.0 * duration / total_duration if total_duration else 0.0
        print(
            f"{provider}: nodes={count} ({count_ratio:.2f}%), "
            f"node_duration={duration / 1000.0:.3f}ms ({duration_ratio:.2f}%)"
        )

    cpu_events = [
        event for event in node_events if event["args"]["provider"] == "CPUExecutionProvider"
    ]
    cpu_ops = Counter(event.get("args", {}).get("op_name", "unknown") for event in cpu_events)
    print("cpu_op_types=" + (", ".join(f"{name}:{count}" for name, count in cpu_ops.most_common()) or "none"))
    if show_cpu_nodes:
        for event in cpu_events:
            print(
                "  cpu_node="
                f"{event.get('name', 'unknown')} "
                f"op={event.get('args', {}).get('op_name', 'unknown')} "
                f"duration={float(event.get('dur', 0.0)) / 1000.0:.6f}ms"
            )


def profile_model(
    model_path: Path,
    profile_path: Path,
    device_id: int,
    feed_builder,
    show_cpu_nodes: bool,
) -> None:
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    session = create_profile_session(model_path, device_id)
    feed = feed_builder(session)
    run_with_io_binding(session, feed, device_id)
    saved_profile = move_profile(session, profile_path)
    summarize_profile(model_path, saved_profile, show_cpu_nodes)


def main() -> None:
    args = parse_args()
    preload_cuda_libraries()
    if args.model in {"all", "talker"}:
        profile_model(
            args.onnx_dir / "talker" / "talker_core.onnx",
            args.output_dir / "talker_core_profile.json",
            args.device_id,
            lambda session: build_talker_feed(session, args.talker_past_len),
            args.show_cpu_nodes,
        )
    if args.model in {"all", "tokenizer"}:
        profile_model(
            args.onnx_dir / "tokenizer" / "tokenizer12hz_decode_chunk.onnx",
            args.output_dir / "tokenizer12hz_decode_chunk_profile.json",
            args.device_id,
            lambda session: build_tokenizer_feed(
                session,
                args.tokenizer_code_len,
                args.tokenizer_context_frames,
            ),
            args.show_cpu_nodes,
        )


if __name__ == "__main__":
    main()
