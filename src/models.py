from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import time
import numpy as np

from src.OnnxSessionRunner import ORT_INPUT_DTYPES, OnnxSessionRunner, is_ortvalue

from src.builders import (
    DEFAULT_MODEL_PATH,
    DEFAULT_ONNX_DIR,
    BaseVoiceClonePromptBuilder,
    PromptInputs,
    VoiceClonePromptItem,
    normalize_compute_dtype,
)
from src.sampling import apply_repetition_penalty, sample_token
from src.tokenizer_decode_aux import (
    TOKENIZER_DECODE_AUX_INPUT_NAMES,
    build_tokenizer_decode_aux_inputs,
)


DEFAULT_PROMPT_PROVIDERS = ["CPUExecutionProvider"]
DEFAULT_RUNTIME_PROVIDERS = ["CUDAExecutionProvider"]
DEFAULT_MAX_TEXT_CHUNK_CHARS = 64
DEFAULT_MIN_TEXT_CHUNK_CHARS = 16
DEFAULT_STREAM_AUDIO_CHUNK_FRAMES = 12
DEFAULT_STREAM_LEFT_CONTEXT_FRAMES = 25
DEFAULT_STREAM_MAX_NEW_TOKENS = 2048
DEFAULT_STREAM_MIN_NEW_TOKENS = 2
DEFAULT_STREAM_SEED = 1234
DEFAULT_STREAM_DEBUG = os.environ.get("QWEN3TTS_DEBUG_STREAM", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
DEFAULT_STREAM_ANCHOR_TEXT = "我将使用这个声音继续为您为您朗读后面的文章。"
DEFAULT_STREAM_HISTORY_CODE_FRAMES = 256
DEFAULT_STREAM_ANCHOR_CACHE_ENTRIES = max(
    0,
    int(os.environ.get("QWEN3TTS_ANCHOR_CACHE_ENTRIES", "16")),
)


def _array_fingerprint(value: np.ndarray) -> tuple[tuple[int, ...], str, str]:
    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.blake2b(array.tobytes(), digest_size=16).hexdigest()
    return tuple(int(dim) for dim in array.shape), array.dtype.str, digest


def _build_exact_talker_core_attention_mask(
    attention_mask: np.ndarray,
    cache_position: np.ndarray,
    dtype: np.dtype,
) -> np.ndarray:
    """Convert a 2D padding mask into the exact 4D causal mask used by talker_core."""
    attention_mask = np.asarray(attention_mask)
    if attention_mask.ndim != 2:
        raise ValueError(f"expected 2D attention_mask, got shape {attention_mask.shape}")

    cache_position = np.asarray(cache_position, dtype=np.int64).reshape(-1)
    batch_size, key_len = attention_mask.shape
    query_len = int(cache_position.shape[0])
    dtype = np.dtype(dtype)
    if not np.issubdtype(dtype, np.floating):
        raise TypeError(f"exact talker_core attention mask requires a floating dtype, got {dtype}")

    mask = np.full((batch_size, 1, query_len, key_len), np.finfo(dtype).min, dtype=dtype)
    key_positions = np.arange(key_len, dtype=np.int64).reshape(1, 1, 1, key_len)
    query_positions = cache_position.reshape(1, 1, query_len, 1)
    key_valid = attention_mask[:, None, None, :] != 0
    if query_len == key_len:
        query_valid = attention_mask[:, None, :, None] != 0
    else:
        query_valid = np.ones((batch_size, 1, query_len, 1), dtype=bool)
    valid = key_valid & query_valid & (key_positions <= query_positions)
    mask[valid] = 0
    return np.ascontiguousarray(mask)


@dataclass
class TalkerPrefillOutputs:
    prompt: PromptInputs
    logits: np.ndarray
    last_hidden: Any
    past_key_values: tuple[tuple[Any, Any], ...]
    raw_outputs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def next_token_logits(self) -> np.ndarray:
        return self.logits[:, -1, :]

    @property
    def past_kv(self) -> tuple[tuple[Any, Any], ...]:
        return self.past_key_values


@dataclass
class FrameDecodeStepOutputs:
    logits: np.ndarray
    last_hidden: Any
    codebook_tokens: np.ndarray
    frame_embed: Any | None
    past_key_values: tuple[tuple[Any, Any], ...]
    raw_outputs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def next_token_logits(self) -> np.ndarray:
        return self.logits[:, -1, :]

    @property
    def past_kv(self) -> tuple[tuple[Any, Any], ...]:
        return self.past_key_values


@dataclass
class CodeGenerationOutputs:
    codes: np.ndarray
    stopped: bool
    stop_reason: str
    generated_frames: int
    prefill: TalkerPrefillOutputs
    last_step: FrameDecodeStepOutputs | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AudioGenerationOutputs:
    audio: np.ndarray
    sample_rate: int
    lengths: np.ndarray
    codes: np.ndarray
    context_frames: int
    generated_frames: int
    stopped: bool
    stop_reason: str
    code_generation: CodeGenerationOutputs | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VoiceCloneReference:
    ref_text: str
    ref_code: np.ndarray
    speaker_embedding: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


class GenerationTimer:
    def __init__(self) -> None:
        self._started_at = time.perf_counter()
        self._records: dict[str, list[float]] = {}

    def add(self, name: str, seconds: float) -> None:
        self._records.setdefault(str(name), []).append(float(seconds))

    def summary(self) -> dict[str, dict[str, float | int]]:
        total_elapsed = time.perf_counter() - self._started_at
        summary: dict[str, dict[str, float | int]] = {
            "total": {
                "count": 1,
                "total_seconds": float(total_elapsed),
                "avg_seconds": float(total_elapsed),
                "min_seconds": float(total_elapsed),
                "max_seconds": float(total_elapsed),
            }
        }
        for name, values in self._records.items():
            if not values:
                continue
            total = float(sum(values))
            count = int(len(values))
            summary[name] = {
                "count": count,
                "total_seconds": total,
                "avg_seconds": total / count,
                "min_seconds": float(min(values)),
                "max_seconds": float(max(values)),
            }
        return summary


class Qwen3TTSOnnxModelBase:
    """Shared ONNX runtime layer for prompt -> codes -> audio."""

    prompt_builder_cls = None

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        onnx_dir: str | Path = DEFAULT_ONNX_DIR,
        providers: Optional[list[str]] = None,
        prompt_providers: Optional[list[str]] = None,
        dtype: np.dtype | str = np.float32,
    ) -> None:
        self.model_path = Path(model_path)
        self.onnx_dir = Path(onnx_dir)
        self.providers = list(providers) if providers is not None else list(DEFAULT_RUNTIME_PROVIDERS)
        self.prompt_providers = list(prompt_providers) if prompt_providers is not None else list(DEFAULT_PROMPT_PROVIDERS)
        self.dtype = normalize_compute_dtype(dtype)
        self.talker_core_onnx_path = self.onnx_dir / "talker" / "talker_core.onnx"
        self.sub_talker_sample_onnx_path = self.onnx_dir / "decode" / "sub_talker_sample.onnx"
        self.tokenizer_decode_chunk_frames = 300
        self.tokenizer_decode_context_frames = 25
        self._talker_core_output_names: list[str] | None = None
        self._talker_core_kv_output_names: tuple[tuple[str, str], ...] | None = None
        self._decode_exact_attention_mask_cache: dict[tuple[int, int], np.ndarray] = {}
        self._tokenizer_decode_aux_input_cache: dict[int, dict[str, Any]] = {}
        self._decode_cache_position_cache: dict[int, np.ndarray] = {}
        self._suppressed_main_codec_tokens_cache: dict[int, np.ndarray] = {}
        self._stream_anchor_cache: OrderedDict[Any, np.ndarray] = OrderedDict()
        self._stream_anchor_cache_lock = threading.Lock()
        self._stream_anchor_cache_hits = 0
        self._stream_anchor_cache_misses = 0
        self.stream_anchor_cache_entries = int(DEFAULT_STREAM_ANCHOR_CACHE_ENTRIES)
        self.audio_sample_rate, self.decode_upsample_rate = self._load_tokenizer_audio_config()

        self.prompt_builder = self._make_prompt_builder()
        self.talker_core_max_cache_position = self._load_talker_core_max_cache_position()
        self.talker_core_runner = OnnxSessionRunner(
            self.talker_core_onnx_path,
            providers=self.providers,
            name="talker_core",
            use_iobinding=True,
        )
        self._validate_talker_core_session()
        self.sub_talker_sample_runner = OnnxSessionRunner(
            self.sub_talker_sample_onnx_path,
            providers=self.providers,
            name="sub_talker_sample",
            use_iobinding=True,
            log_severity_level=None,
        )
        self._validate_sub_talker_sample_session()
        self.tokenizer_decode_runner = OnnxSessionRunner(
            self._tokenizer_decode_path(),
            providers=self.providers,
            name="tokenizer_decode",
            use_iobinding=True,
        )
        self._validate_tokenizer_decode_session()

    def _tokenizer_decode_path(self) -> Path:
        return self.onnx_dir / "tokenizer" / "tokenizer12hz_decode_chunk.onnx"

    def _get_stream_anchor_cache(self, key: Any) -> np.ndarray | None:
        if self.stream_anchor_cache_entries <= 0:
            return None
        with self._stream_anchor_cache_lock:
            cached = self._stream_anchor_cache.get(key)
            if cached is None:
                self._stream_anchor_cache_misses += 1
                return None
            self._stream_anchor_cache.move_to_end(key)
            self._stream_anchor_cache_hits += 1
            return np.ascontiguousarray(cached.copy())

    def _put_stream_anchor_cache(self, key: Any, anchor_code: np.ndarray) -> None:
        if self.stream_anchor_cache_entries <= 0:
            return
        cached = np.ascontiguousarray(np.asarray(anchor_code, dtype=np.int64).copy())
        with self._stream_anchor_cache_lock:
            self._stream_anchor_cache[key] = cached
            self._stream_anchor_cache.move_to_end(key)
            while len(self._stream_anchor_cache) > self.stream_anchor_cache_entries:
                self._stream_anchor_cache.popitem(last=False)

    def clear_stream_anchor_cache(self) -> None:
        """Clear process-local fixed-anchor codes and reset cache statistics."""
        with self._stream_anchor_cache_lock:
            self._stream_anchor_cache.clear()
            self._stream_anchor_cache_hits = 0
            self._stream_anchor_cache_misses = 0

    def stream_anchor_cache_info(self) -> dict[str, int]:
        with self._stream_anchor_cache_lock:
            return {
                "entries": len(self._stream_anchor_cache),
                "max_entries": int(self.stream_anchor_cache_entries),
                "hits": int(self._stream_anchor_cache_hits),
                "misses": int(self._stream_anchor_cache_misses),
            }

    def _make_prompt_builder(self):
        if self.prompt_builder_cls is None:
            return None
        return self.prompt_builder_cls(
            model_path=self.model_path,
            onnx_dir=self.onnx_dir,
            providers=self.prompt_providers,
            dtype=self.dtype,
        )

    def _validate_talker_core_session(self) -> None:
        runner = self.talker_core_runner
        num_layers = int(self.prompt_builder.talker_config["num_hidden_layers"])
        required_inputs = {"inputs_embeds", "attention_mask", "cache_position"}
        required_outputs = {"logits", "last_hidden"}
        for layer_id in range(num_layers):
            required_inputs.update({f"past_key_{layer_id}", f"past_value_{layer_id}"})
            required_outputs.update({f"new_past_key_{layer_id}", f"new_past_value_{layer_id}"})
        missing_inputs = sorted(required_inputs - set(runner.input_names))
        missing_outputs = sorted(required_outputs - set(runner.output_names))
        if missing_inputs or missing_outputs:
            raise ValueError(
                "talker_core.onnx must accept inputs_embeds/attention_mask/cache_position/past_kv "
                "and return logits/last_hidden/new_past_kv. "
                f"missing_inputs={missing_inputs}, missing_outputs={missing_outputs}, "
                f"path={runner.path}"
            )
        attention_mask_meta = runner.input_metas.get("attention_mask")
        attention_mask_shape = getattr(attention_mask_meta, "shape", None) if attention_mask_meta is not None else None
        if attention_mask_shape is None or len(tuple(attention_mask_shape)) != 4:
            raise ValueError(
                "talker_core.onnx must be the optimized exact-mask version with "
                "attention_mask shape [batch, 1, seq_len, full_len]. "
                f"got shape={attention_mask_shape}, path={runner.path}"
            )
        self._validate_runner_input_dtype(runner, "inputs_embeds")

    def _validate_sub_talker_sample_session(self) -> None:
        runner = self.sub_talker_sample_runner
        required_inputs = {"first_token", "last_hidden", "text_embed", "residual_random_u"}
        required_outputs = {"codebook_tokens", "frame_embed", "decode_embed"}
        missing_inputs = sorted(required_inputs - set(runner.input_names))
        missing_outputs = sorted(required_outputs - set(runner.output_names))
        if missing_inputs or missing_outputs:
            raise ValueError(
                "sub_talker_sample.onnx must accept first_token/last_hidden/text_embed/residual_random_u "
                "and return codebook_tokens/frame_embed/decode_embed. "
                f"missing_inputs={missing_inputs}, missing_outputs={missing_outputs}, "
                f"path={runner.path}"
            )
        self._validate_runner_input_dtype(runner, "last_hidden")
        self._validate_runner_input_dtype(runner, "text_embed")

    def _validate_runner_input_dtype(self, runner: OnnxSessionRunner, input_name: str) -> None:
        input_meta = runner.input_metas.get(input_name)
        input_dtype = ORT_INPUT_DTYPES.get(input_meta.type) if input_meta is not None else None
        if input_dtype is None:
            return
        input_dtype = np.dtype(input_dtype)
        if input_dtype != self.dtype:
            raise ValueError(
                f"{runner.name}.{input_name} dtype mismatch: ONNX expects {input_dtype}, "
                f"but requested dtype is {self.dtype}. Use matching ONNX exports or pass dtype={input_dtype}."
            )

    def _validate_tokenizer_decode_session(self) -> None:
        required_inputs = {"audio_codes", "context_frames", *TOKENIZER_DECODE_AUX_INPUT_NAMES}
        required_outputs = {"audio_values", "lengths"}
        runner = self.tokenizer_decode_runner
        missing_inputs = sorted(required_inputs - set(runner.input_names))
        missing_outputs = sorted(required_outputs - set(runner.output_names))
        if missing_inputs or missing_outputs:
            raise ValueError(
                "tokenizer12hz_decode_chunk.onnx must accept audio_codes/context_frames "
                "and return audio_values/lengths. "
                f"missing_inputs={missing_inputs}, missing_outputs={missing_outputs}, "
                f"path={runner.path}"
            )

    def _tokenizer_decode_aux_inputs(self, codes_length: int) -> dict[str, Any]:
        runner = self.tokenizer_decode_runner
        codes_length = int(codes_length)
        cached = self._tokenizer_decode_aux_input_cache.get(codes_length)
        if cached is not None:
            return cached

        mask_meta = runner.input_metas["attention_mask"]
        input_dtype = ORT_INPUT_DTYPES.get(mask_meta.type)
        if input_dtype is None:
            raise TypeError(
                f"unsupported tokenizer attention_mask dtype: {mask_meta.type}"
            )
        aux = build_tokenizer_decode_aux_inputs(codes_length, dtype=input_dtype)
        if runner.output_device == "cuda" and runner.use_iobinding:
            aux = {
                name: runner.to_device_ortvalue(
                    value,
                    device="cuda",
                    device_id=runner.output_device_id,
                )
                for name, value in aux.items()
            }
        # Normal chunks use only a couple of lengths. Bound the cache so many
        # different final partial chunks cannot accumulate GPU memory forever.
        while len(self._tokenizer_decode_aux_input_cache) >= 8:
            oldest_length = next(iter(self._tokenizer_decode_aux_input_cache))
            del self._tokenizer_decode_aux_input_cache[oldest_length]
        self._tokenizer_decode_aux_input_cache[codes_length] = aux
        return aux

    def _load_tokenizer_audio_config(self) -> tuple[int, int]:
        config_path = self.model_path / "speech_tokenizer" / "config.json"
        if not config_path.exists():
            return 24000, 1920
        with config_path.open("r", encoding="utf-8") as f:
            config = json.load(f)
        return int(config.get("output_sample_rate", 24000)), int(config.get("decode_upsample_rate", 1920))

    def _load_talker_core_max_cache_position(self) -> int | None:
        override = os.environ.get("QWEN_TTS_ONNX_MAX_CACHE_POSITION")
        if override:
            return int(override)
        if self.prompt_builder is None:
            return None
        value = self.prompt_builder.talker_config.get("max_position_embeddings")
        return None if value is None else int(value)

    def run_prefill(
        self,
        prompt: PromptInputs,
        timing: GenerationTimer | None = None,
        debug_context: dict[str, Any] | None = None,
    ) -> TalkerPrefillOutputs:
        runner = self.talker_core_runner
        output_names = list(runner.output_names)
        feed = self._make_talker_core_prefill_feed(prompt)
        self._print_stream_debug_feed("talker_core_prefill", feed, debug_context)
        start = time.perf_counter()
        outputs = runner.run(
            output_names=output_names,
            feed=feed,
            use_iobinding=runner.use_iobinding,
            copy_outputs_to_cpu=not runner.use_iobinding,
        )
        if timing is not None:
            timing.add("talker_core_prefill", time.perf_counter() - start)
        raw_outputs = {
            name: output
            for name, output in zip(output_names, outputs)
        }
        logits = self._to_cpu_numpy(raw_outputs["logits"], "logits")
        last_hidden = raw_outputs["last_hidden"]
        past_key_values = self._collect_talker_core_past_key_values(raw_outputs)
        return TalkerPrefillOutputs(
            prompt=prompt,
            logits=logits,
            last_hidden=last_hidden,
            past_key_values=past_key_values,
            raw_outputs={},
            metadata={
                "prefill_output_names": output_names,
                "talker_core_use_iobinding": bool(runner.use_iobinding),
                "prompt_metadata": dict(prompt.metadata),
                "split_talker": True,
            },
        )

    def _get_talker_core_output_names(self) -> list[str]:
        if self._talker_core_output_names is None:
            self._talker_core_output_names = list(self.talker_core_runner.output_names)
        return self._talker_core_output_names

    def _get_talker_core_kv_output_names(self) -> tuple[tuple[str, str], ...]:
        if self._talker_core_kv_output_names is None:
            key_prefix = "new_past_key_"
            value_prefix = "new_past_value_"
            layer_ids = sorted(
                int(name.removeprefix(key_prefix))
                for name in self.talker_core_runner.output_names
                if name.startswith(key_prefix)
            )
            self._talker_core_kv_output_names = tuple(
                (f"{key_prefix}{layer_id}", f"{value_prefix}{layer_id}")
                for layer_id in layer_ids
            )
        return self._talker_core_kv_output_names

    def _collect_talker_core_past_key_values(self, raw_outputs: dict[str, Any]) -> tuple[tuple[Any, Any], ...]:
        return tuple(
            (raw_outputs[key_name], raw_outputs[value_name])
            for key_name, value_name in self._get_talker_core_kv_output_names()
        )

    @staticmethod
    def _to_cpu_numpy(value: Any, name: str) -> np.ndarray:
        if is_ortvalue(value):
            try:
                return value.numpy()
            except Exception as exc:
                raise RuntimeError(f"{name} must be CPU-bound to convert to numpy") from exc
        return np.asarray(value)

    def _debug_value_summary(self, value: Any) -> dict[str, Any]:
        summary: dict[str, Any] = {"shape": self._value_shape(value)}
        if is_ortvalue(value):
            summary["dtype"] = "OrtValue"
            return summary
        array = np.asarray(value)
        summary["dtype"] = str(array.dtype)
        return summary

    def _debug_feed_summary(self, feed: dict[str, Any]) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        past_key_ids = sorted(
            int(match.group(1))
            for name in feed
            if (match := re.fullmatch(r"past_key_(\d+)", name))
        )
        for name, value in feed.items():
            if re.fullmatch(r"past_(key|value)_\d+", name):
                continue
            summary[name] = self._debug_value_summary(value)
        if past_key_ids:
            first_layer = past_key_ids[0]
            first_key = feed.get(f"past_key_{first_layer}")
            first_value = feed.get(f"past_value_{first_layer}")
            summary["past_key_values"] = {
                "layers": int(len(past_key_ids)),
                "first_key": self._debug_value_summary(first_key) if first_key is not None else None,
                "first_value": self._debug_value_summary(first_value) if first_value is not None else None,
            }
        return summary

    @staticmethod
    def _should_print_stream_debug_feed(stage: str, debug_context: dict[str, Any]) -> bool:
        step_in_segment = debug_context.get("step_in_segment")
        if stage in {"sub_talker_sample", "talker_core_decode"} and step_in_segment not in {None, 0}:
            return False
        return True

    def _print_stream_debug_feed(
        self,
        stage: str,
        feed: dict[str, Any],
        debug_context: dict[str, Any] | None,
    ) -> None:
        if not debug_context or not debug_context.get("debug_stream", False):
            return
        if not self._should_print_stream_debug_feed(stage, debug_context):
            return
        cache_position = feed.get("cache_position")
        cache_position_summary = None
        if cache_position is not None:
            cache_position_summary = self._debug_value_summary(cache_position)
        print(
            "[stream-debug][feed] "
            f"stage={stage} "
            f"segment_index={debug_context.get('segment_index')} "
            f"segment_source={debug_context.get('segment_source')} "
            f"segment_text={debug_context.get('segment_text')!r} "
            f"step_in_segment={debug_context.get('step_in_segment')} "
            f"global_frame={debug_context.get('global_frame')} "
            f"cache_position={cache_position_summary} "
            f"inputs={self._debug_feed_summary(feed)}",
            flush=True,
        )

    def _print_decode_error_context(
        self,
        stage: str,
        exc: Exception,
        feed: dict[str, Any],
        debug_context: dict[str, Any] | None,
        *,
        generation_step: int,
        first_token: int | np.ndarray,
        past_key_values: tuple[tuple[Any, Any], ...] | None = None,
    ) -> None:
        cache_position = feed.get("cache_position")
        past_len = None
        if past_key_values is not None:
            try:
                past_len = self._past_kv_length(past_key_values)
            except Exception as past_exc:  # noqa: BLE001 - diagnostic path only.
                past_len = f"unavailable({past_exc})"
        print(
            "[tts-decode-error] "
            f"stage={stage} "
            f"error={exc!r} "
            f"segment_index={None if debug_context is None else debug_context.get('segment_index')} "
            f"segment_source={None if debug_context is None else debug_context.get('segment_source')} "
            f"segment_text={None if debug_context is None else debug_context.get('segment_text')!r} "
            f"step_in_segment={None if debug_context is None else debug_context.get('step_in_segment')} "
            f"global_frame={None if debug_context is None else debug_context.get('global_frame')} "
            f"generation_step={int(generation_step)} "
            f"first_token={np.asarray(first_token).reshape(-1).tolist()} "
            f"past_len={past_len} "
            f"cache_position={None if cache_position is None else self._debug_value_summary(cache_position)} "
            f"feed={self._debug_feed_summary(feed)}",
            flush=True,
        )

    def _make_talker_core_prefill_feed(self, prompt: PromptInputs) -> dict[str, Any]:
        feed = prompt.to_prefill_feed()
        inputs_embeds = np.asarray(feed["inputs_embeds"], dtype=self.dtype)
        batch_size = int(inputs_embeds.shape[0])
        seq_len = int(inputs_embeds.shape[1])
        attention_mask = np.ascontiguousarray(feed["attention_mask"])
        cache_position = np.arange(seq_len, dtype=np.int64)
        attention_mask = _build_exact_talker_core_attention_mask(
            attention_mask=attention_mask,
            cache_position=cache_position,
            dtype=self._talker_core_attention_mask_dtype(),
        )
        core_feed: dict[str, Any] = {
            "inputs_embeds": np.ascontiguousarray(inputs_embeds),
            "attention_mask": attention_mask,
            "cache_position": cache_position,
        }
        for layer_id, (key, value) in enumerate(self._empty_past_key_values(batch_size=batch_size)):
            core_feed[f"past_key_{layer_id}"] = key
            core_feed[f"past_value_{layer_id}"] = value
        return core_feed

    def _talker_core_attention_mask_dtype(self) -> np.dtype:
        attention_mask_meta = self.talker_core_runner.input_metas.get("attention_mask")
        dtype = ORT_INPUT_DTYPES.get(attention_mask_meta.type) if attention_mask_meta is not None else None
        if dtype is None:
            raise TypeError(
                "talker_core.attention_mask has an unsupported ONNX dtype: "
                f"{None if attention_mask_meta is None else attention_mask_meta.type}"
            )
        return np.dtype(dtype)

    def text_embed_for_decode_step(self, prompt: PromptInputs, generation_step: int) -> np.ndarray:
        generation_step = int(generation_step)
        if generation_step < 0:
            raise ValueError("generation_step must be non-negative")
        if generation_step < prompt.trailing_text_hidden.shape[1]:
            text_embed = prompt.trailing_text_hidden[:, generation_step:generation_step + 1, :]
        else:
            text_embed = prompt.tts_pad_embed
        return np.ascontiguousarray(text_embed.astype(self.dtype, copy=False))

    def run_frame_decode_step(
        self,
        first_token: int | np.ndarray,
        last_hidden: Any,
        past_key_values: tuple[tuple[Any, Any], ...],
        text_embed: np.ndarray,
        generation_step: int,
        rng: np.random.Generator,
        return_frame_embed: bool = False,
        timing: GenerationTimer | None = None,
        debug_context: dict[str, Any] | None = None,
    ) -> FrameDecodeStepOutputs:
        return self._run_split_frame_decode_step(
            first_token=first_token,
            last_hidden=last_hidden,
            past_key_values=past_key_values,
            text_embed=text_embed,
            generation_step=generation_step,
            rng=rng,
            return_frame_embed=return_frame_embed,
            timing=timing,
            debug_context=debug_context,
        )

    def _run_split_frame_decode_step(
        self,
        first_token: int | np.ndarray,
        last_hidden: Any,
        past_key_values: tuple[tuple[Any, Any], ...],
        text_embed: np.ndarray,
        generation_step: int,
        rng: np.random.Generator,
        return_frame_embed: bool = False,
        timing: GenerationTimer | None = None,
        debug_context: dict[str, Any] | None = None,
    ) -> FrameDecodeStepOutputs:
        sample_runner = self.sub_talker_sample_runner
        sample_output_names = ["codebook_tokens", "decode_embed"]
        if return_frame_embed:
            sample_output_names.insert(1, "frame_embed")
        sample_feed = self._make_sub_talker_sample_feed(
            first_token=first_token,
            last_hidden=last_hidden,
            text_embed=text_embed,
            residual_random_u=np.asarray(
                rng.random((self._value_shape(last_hidden)[0], self._num_code_groups() - 1)),
                dtype=np.float32,
            ),
        )
        self._print_stream_debug_feed("sub_talker_sample", sample_feed, debug_context)
        start = time.perf_counter()
        try:
            sample_outputs = sample_runner.run(
                output_names=sample_output_names,
                feed=sample_feed,
                use_iobinding=sample_runner.use_iobinding,
                copy_outputs_to_cpu=not sample_runner.use_iobinding,
            )
        except Exception as exc:
            self._print_decode_error_context(
                "sub_talker_sample",
                exc,
                sample_feed,
                debug_context,
                generation_step=generation_step,
                first_token=first_token,
                past_key_values=past_key_values,
            )
            raise
        if timing is not None:
            timing.add("sub_talker_sample", time.perf_counter() - start)
        sample_raw = {
            name: output
            for name, output in zip(sample_output_names, sample_outputs)
        }

        core_runner = self.talker_core_runner
        core_output_names = self._get_talker_core_output_names()
        core_feed = self._make_talker_core_decode_feed(
            decode_embed=sample_raw["decode_embed"],
            past_key_values=past_key_values,
        )
        self._print_stream_debug_feed("talker_core_decode", core_feed, debug_context)
        start = time.perf_counter()
        try:
            core_outputs = core_runner.run(
                output_names=core_output_names,
                feed=core_feed,
                use_iobinding=core_runner.use_iobinding,
                copy_outputs_to_cpu=not core_runner.use_iobinding,
            )
        except Exception as exc:
            self._print_decode_error_context(
                "talker_core_decode",
                exc,
                core_feed,
                debug_context,
                generation_step=generation_step,
                first_token=first_token,
                past_key_values=past_key_values,
            )
            raise
        if timing is not None:
            timing.add("talker_core_decode", time.perf_counter() - start)
        core_raw = {
            name: output
            for name, output in zip(core_output_names, core_outputs)
        }

        logits = self._to_cpu_numpy(core_raw["logits"], "logits")
        codebook_tokens = self._to_cpu_numpy(sample_raw["codebook_tokens"], "codebook_tokens").astype(
            np.int64,
            copy=False,
        )
        last_hidden = core_raw["last_hidden"]
        past_key_values = self._collect_talker_core_past_key_values(core_raw)
        frame_embed = sample_raw.get("frame_embed") if return_frame_embed else None

        return FrameDecodeStepOutputs(
            logits=logits,
            last_hidden=last_hidden,
            codebook_tokens=codebook_tokens,
            frame_embed=frame_embed,
            past_key_values=past_key_values,
            raw_outputs={},
            metadata={
                "sample_output_names": sample_output_names,
                "core_output_names": core_output_names,
                "use_iobinding": bool(sample_runner.use_iobinding and core_runner.use_iobinding),
                "generation_step": int(generation_step),
                "split_talker": True,
            },
        )

    def run_frame_decode_from_prefill(
        self,
        prefill: TalkerPrefillOutputs,
        first_token: int | np.ndarray,
        generation_step: int = 0,
        rng: np.random.Generator | None = None,
        return_frame_embed: bool = False,
        timing: GenerationTimer | None = None,
    ) -> FrameDecodeStepOutputs:
        rng = self._resolve_rng(rng=rng, seed=None)
        text_embed = self.text_embed_for_decode_step(prefill.prompt, generation_step)
        return self.run_frame_decode_step(
            first_token=first_token,
            last_hidden=prefill.last_hidden,
            past_key_values=prefill.past_key_values,
            text_embed=text_embed,
            generation_step=generation_step,
            rng=rng,
            return_frame_embed=return_frame_embed,
            timing=timing,
        )

    def run_next_frame_decode(
        self,
        previous: FrameDecodeStepOutputs,
        prompt: PromptInputs,
        first_token: int | np.ndarray,
        generation_step: int,
        rng: np.random.Generator | None = None,
        return_frame_embed: bool = False,
        timing: GenerationTimer | None = None,
    ) -> FrameDecodeStepOutputs:
        rng = self._resolve_rng(rng=rng, seed=None)
        text_embed = self.text_embed_for_decode_step(prompt, generation_step)
        return self.run_frame_decode_step(
            first_token=first_token,
            last_hidden=previous.last_hidden,
            past_key_values=previous.past_key_values,
            text_embed=text_embed,
            generation_step=generation_step,
            rng=rng,
            return_frame_embed=return_frame_embed,
            timing=timing,
        )

    def generate_codes_from_prompt(
        self,
        prompt: PromptInputs,
        max_new_tokens: int = 2048,
        do_sample: bool | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
        min_new_tokens: int = 0,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        return_frame_embed: bool = False,
        timing: GenerationTimer | None = None,
        release_runtime_state: bool = False,
    ) -> CodeGenerationOutputs:
        rng = self._resolve_rng(rng=rng, seed=seed)
        eos_token_id = self._codec_eos_token_id(eos_token_id)
        start = time.perf_counter()
        prefill = self.run_prefill(prompt, timing=timing)
        if timing is not None:
            timing.add("prefill", time.perf_counter() - start)
        requested_max_new_tokens = int(max_new_tokens)
        prefill_past_len = self._past_kv_length(prefill.past_key_values)
        if str(os.environ.get("QWEN_TTS_DEBUG_LENGTHS", "")).lower() in {"1", "true", "yes", "on"}:
            debug_info = dict(prompt.metadata.get("debug_tts_segment") or {})
            requested_max_codec_frames = max(int(requested_max_new_tokens) - 1, 1)
            print(
                "[tts-length] "
                f"segment_index={debug_info.get('segment_index')} "
                f"segment_source={debug_info.get('segment_source')} "
                f"segment_chars={debug_info.get('segment_chars')} "
                f"segment_preview={debug_info.get('segment_preview')!r} "
                f"inputs_embeds_len={int(prompt.inputs_embeds.shape[1])} "
                f"attention_mask_len={int(prompt.attention_mask.shape[1])} "
                f"trailing_text_hidden_len={int(prompt.trailing_text_hidden.shape[1])} "
                f"prefill_past_len={int(prefill_past_len)} "
                f"requested_max_new_tokens={requested_max_new_tokens} "
                f"requested_max_codec_frames={int(requested_max_codec_frames)} "
                f"predicted_last_cache_position={int(prefill_past_len + requested_max_codec_frames - 1)} "
                f"max_cache_position={int(self.talker_core_max_cache_position)}",
                flush=True,
            )
        generated = self._generate_code_frames(
            prefill=prefill,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            rng=rng,
            return_frame_embed=return_frame_embed,
            chunk_frames=None,
            timing=timing,
            release_runtime_state=release_runtime_state,
        )
        start = time.perf_counter()
        result = next(generated)
        if timing is not None:
            timing.add("decode_loop", time.perf_counter() - start)
        return result

    def iter_code_chunks_from_prompt(
        self,
        prompt: PromptInputs,
        max_new_tokens: int = 2048,
        chunk_frames: int = 12,
        do_sample: bool | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
        min_new_tokens: int = 0,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        return_frame_embed: bool = False,
        timing: GenerationTimer | None = None,
        release_runtime_state: bool = False,
    ):
        # 固定完整 prompt 的“伪流式”codec 生成入口。
        # 这里文本已经全部在 prompt 里了，只是把自回归生成的 codec frame
        # 按 chunk_frames 分批 yield 出去，便于下游边生成边解码音频。
        rng = self._resolve_rng(rng=rng, seed=seed)
        eos_token_id = self._codec_eos_token_id(eos_token_id)
        # prefill 会把完整 prompt 先跑进 talker_core，并得到第一步采样所需的
        # logits、last_hidden 以及 past_key_values。后续每生成一帧，KV cache 都会增长。
        prefill = self.run_prefill(prompt)
        yield from self._generate_code_frames(
            prefill=prefill,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            rng=rng,
            return_frame_embed=return_frame_embed,
            chunk_frames=chunk_frames,
            timing=timing,
            release_runtime_state=release_runtime_state,
        )

    def decode_codes_to_audio(
        self,
        codes: np.ndarray,
        context_frames: int = 0,
        stopped: bool = False,
        stop_reason: str = "",
        code_generation: CodeGenerationOutputs | None = None,
        metadata: dict[str, Any] | None = None,
        timing: GenerationTimer | None = None,
        left_context_frames: int | None = None,
    ) -> AudioGenerationOutputs:
        audio_codes = self._prepare_audio_codes(codes)
        context_frames = int(context_frames)
        if context_frames < 0:
            raise ValueError("context_frames must be non-negative")
        if context_frames > audio_codes.shape[1]:
            raise ValueError(
                f"context_frames={context_frames} is larger than codes_length={audio_codes.shape[1]}"
            )

        return self._decode_codes_to_audio_chunked(
            audio_codes=audio_codes,
            context_frames=context_frames,
            stopped=stopped,
            stop_reason=stop_reason,
            code_generation=code_generation,
            metadata=metadata,
            timing=timing,
            left_context_frames=left_context_frames,
        )

    def _decode_code_chunk_to_audio(
        self,
        audio_codes: np.ndarray,
        context_frames: int,
        stopped: bool,
        stop_reason: str,
        code_generation: CodeGenerationOutputs | None = None,
        metadata: dict[str, Any] | None = None,
        timing: GenerationTimer | None = None,
    ) -> AudioGenerationOutputs:
        # tokenizer12hz_decode_chunk.onnx 的最小调用单元。
        # audio_codes 可以包含左上下文，context_frames 表示前面多少帧只是上下文，
        # 不应该被当成本次新生成的音频长度来统计。
        generated_frames = int(audio_codes.shape[1] - context_frames)
        if generated_frames == 0:
            return self._empty_audio_generation_output(
                codes=audio_codes,
                context_frames=context_frames,
                stopped=stopped,
                stop_reason=stop_reason,
                code_generation=code_generation,
                metadata=metadata,
            )

        start = time.perf_counter()
        feed: dict[str, Any] = {
            "audio_codes": audio_codes,
            "context_frames": np.array(context_frames, dtype=np.int64),
        }
        feed.update(self._tokenizer_decode_aux_inputs(audio_codes.shape[1]))
        outputs = self.tokenizer_decode_runner.run(
            output_names=["audio_values", "lengths"],
            feed=feed,
            use_iobinding=self.tokenizer_decode_runner.use_iobinding,
        )
        if timing is not None:
            timing.add("tokenizer_decode", time.perf_counter() - start)
        audio_values = np.asarray(outputs[0], dtype=np.float32)
        lengths = np.asarray(outputs[1], dtype=np.int64)
        valid_length = int(lengths.reshape(-1)[0]) if lengths.size else int(audio_values.shape[-1])
        available_length = int(audio_values.shape[-1])
        # ONNX trace 时有固定的最大 chunk 长度；如果模型报告的有效长度超过实际输出，
        # 基本说明导出的 tokenizer decode chunk 太短，需要重新导出。
        if valid_length > available_length:
            raise RuntimeError(
                "tokenizer decode output is shorter than its reported length. "
                f"audio_values.shape={audio_values.shape}, lengths={lengths.tolist()}, "
                f"codes_length={audio_codes.shape[1]}, context_frames={context_frames}, "
                f"path={self.tokenizer_decode_runner.path}. "
                "Re-export tokenizer12hz_decode_chunk.onnx with a large enough chunk trace length."
            )
        valid_length = max(0, valid_length)
        audio = np.ascontiguousarray(audio_values.reshape(audio_values.shape[0], -1)[0, :valid_length])
        return AudioGenerationOutputs(
            audio=audio,
            sample_rate=int(self.audio_sample_rate),
            lengths=lengths,
            codes=audio_codes,
            context_frames=context_frames,
            generated_frames=generated_frames,
            stopped=bool(stopped),
            stop_reason=str(stop_reason),
            code_generation=code_generation,
            metadata={
                "tokenizer_decode_path": str(self.tokenizer_decode_runner.path),
                "decode_upsample_rate": int(self.decode_upsample_rate),
                **(metadata or {}),
            },
        )

    def _decode_codes_to_audio_chunked(
        self,
        audio_codes: np.ndarray,
        context_frames: int,
        stopped: bool,
        stop_reason: str,
        code_generation: CodeGenerationOutputs | None = None,
        metadata: dict[str, Any] | None = None,
        timing: GenerationTimer | None = None,
        left_context_frames: int | None = None,
    ) -> AudioGenerationOutputs:
        # 非 streaming API 最终也走分块 decode，避免一次把很长的 codec 序列喂给
        # tokenizer decoder。这里的分块是“音频解码分块”，不是文本 delta 流式。
        generated_frames = int(audio_codes.shape[1] - context_frames)
        if generated_frames == 0:
            return self._empty_audio_generation_output(
                codes=audio_codes,
                context_frames=context_frames,
                stopped=stopped,
                stop_reason=stop_reason,
                code_generation=code_generation,
                metadata=metadata,
            )

        resolved_left_context_frames = (
            int(self.tokenizer_decode_context_frames)
            if left_context_frames is None
            else int(left_context_frames)
        )
        if resolved_left_context_frames < 0:
            raise ValueError("left_context_frames must be non-negative")

        chunks: list[np.ndarray] = []
        start_frame = int(context_frames)
        total_frames = int(audio_codes.shape[1])
        while start_frame < total_frames:
            end_frame = min(start_frame + int(self.tokenizer_decode_chunk_frames), total_frames)
            # 每块额外带一点左上下文，让 vocoder/tokenizer decoder 在块边界更平滑。
            # 后面只取 decoded.audio 的尾部 expected_samples，把上下文对应的音频裁掉。
            left_context = min(resolved_left_context_frames, start_frame)
            input_start = start_frame - left_context
            code_chunk = audio_codes[:, input_start:end_frame, :]
            decoded = self._decode_code_chunk_to_audio(
                audio_codes=code_chunk,
                context_frames=left_context,
                stopped=False,
                stop_reason="chunk",
                code_generation=None,
                metadata={
                    "chunk_input_start": input_start,
                    "chunk_start_frame": start_frame,
                    "chunk_end_frame": end_frame,
                },
                timing=timing,
            )
            expected_samples = (end_frame - start_frame) * int(self.decode_upsample_rate)
            if decoded.lengths.reshape(-1)[0] < expected_samples:
                raise RuntimeError(
                    "tokenizer decode chunk reported fewer samples than expected: "
                    f"reported={int(decoded.lengths.reshape(-1)[0])}, expected={expected_samples}, "
                    f"frames={start_frame}:{end_frame}, context={left_context}, "
                    f"path={self.tokenizer_decode_runner.path}"
                )
            if decoded.audio.shape[0] < expected_samples:
                raise RuntimeError(
                    "tokenizer decode chunk output is shorter than expected: "
                    f"audio_samples={decoded.audio.shape[0]}, expected_samples={expected_samples}, "
                    f"frames={start_frame}:{end_frame}, context={left_context}, "
                    f"path={self.tokenizer_decode_runner.path}"
                )
            # decoded.audio 包含左上下文产生的音频；只保留本块新增 frame 对应的尾部。
            chunks.append(decoded.audio[-expected_samples:].astype(np.float32, copy=False))
            start_frame = end_frame

        audio = np.concatenate(chunks, axis=0) if chunks else np.zeros((0,), dtype=np.float32)
        return AudioGenerationOutputs(
            audio=np.ascontiguousarray(audio.astype(np.float32, copy=False)),
            sample_rate=int(self.audio_sample_rate),
            lengths=np.array([[audio.shape[0]]], dtype=np.int64),
            codes=audio_codes,
            context_frames=int(context_frames),
            generated_frames=generated_frames,
            stopped=bool(stopped),
            stop_reason=str(stop_reason),
            code_generation=code_generation,
            metadata={
                "tokenizer_decode_path": str(self.tokenizer_decode_runner.path),
                "decode_upsample_rate": int(self.decode_upsample_rate),
                "chunk_frames": int(self.tokenizer_decode_chunk_frames),
                "left_context_frames": int(resolved_left_context_frames),
                "num_audio_chunks": len(chunks),
                **(metadata or {}),
            },
        )

    def decode_generation_to_audio(
        self,
        generation: CodeGenerationOutputs,
        ref_code: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
        timing: GenerationTimer | None = None,
    ) -> AudioGenerationOutputs:
        audio_codes, context_frames = self._codes_for_audio_decode(
            generated_codes=generation.codes,
            prompt=generation.prefill.prompt,
            ref_code=ref_code,
        )
        return self.decode_codes_to_audio(
            codes=audio_codes,
            context_frames=context_frames,
            stopped=generation.stopped,
            stop_reason=generation.stop_reason,
            code_generation=generation,
            metadata={
                "generated_codes_shape": tuple(int(dim) for dim in generation.codes.shape),
                **(metadata or {}),
            },
            timing=timing,
        )

    def generate_audio_from_prompt(
        self,
        prompt: PromptInputs,
        max_new_tokens: int = 2048,
        do_sample: bool | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
        min_new_tokens: int = 0,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        timing: GenerationTimer | None = None,
    ) -> AudioGenerationOutputs:
        start = time.perf_counter()
        generation = self.generate_codes_from_prompt(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            rng=rng,
            seed=seed,
            timing=timing,
            release_runtime_state=True,
        )
        if timing is not None:
            timing.add("code_generation", time.perf_counter() - start)
        # Audio decode only needs the prompt metadata/ref codes and generated codec ids.
        # Drop talker KV/hidden OrtValue references before running tokenizer decode so
        # complete-prompt segment generation does not keep previous GPU outputs alive.
        self._release_code_generation_runtime(generation)
        start = time.perf_counter()
        audio = self.decode_generation_to_audio(generation, timing=timing)
        if timing is not None:
            timing.add("audio_decode", time.perf_counter() - start)
        return audio

    def iter_audio_chunks_from_prompt(
        self,
        prompt: PromptInputs,
        max_new_tokens: int = 2048,
        chunk_frames: int = 12,
        do_sample: bool | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
        min_new_tokens: int = 0,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        left_context_frames: int | None = None,
    ):
        # 完整 prompt 的音频分块入口：先分块生成 codec，再把“尚未解码过”的新增
        # codec frame 解成音频块。注意这不是文本增量流式，文本在进入本函数前已经完整。
        if left_context_frames is not None and int(left_context_frames) < 0:
            raise ValueError("left_context_frames must be non-negative")
        generated_so_far = np.zeros((1, 0, self._num_code_groups()), dtype=np.int64)
        previous_generated_frames = 0
        last_code_chunk: CodeGenerationOutputs | None = None
        code_chunks = self.iter_code_chunks_from_prompt(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            chunk_frames=chunk_frames,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            rng=rng,
            seed=seed,
            release_runtime_state=True,
        )
        try:
            for code_chunk in code_chunks:
                last_code_chunk = code_chunk
                if code_chunk.codes.shape[1] > 0:
                    generated_so_far = np.concatenate([generated_so_far, code_chunk.codes], axis=1)

                audio_codes, reference_context_frames = self._codes_for_audio_decode(
                    generated_codes=generated_so_far,
                    prompt=prompt,
                )
                # reference_context_frames 是参考音频/ref_code 的上下文长度；
                # previous_generated_frames 是前面已经吐给用户的生成帧。
                # 两者相加后，decode_codes_to_audio 只会返回这次新增 code_chunk 对应的音频。
                context_frames = reference_context_frames + previous_generated_frames
                audio = self.decode_codes_to_audio(
                    codes=audio_codes,
                    context_frames=context_frames,
                    stopped=code_chunk.stopped,
                    stop_reason=code_chunk.stop_reason,
                    code_generation=code_chunk,
                    metadata={
                        "chunk_code_frames": int(code_chunk.codes.shape[1]),
                        "generated_frames_total": int(generated_so_far.shape[1]),
                        "reference_context_frames": int(reference_context_frames),
                        "left_context_frames": (
                            int(self.tokenizer_decode_context_frames)
                            if left_context_frames is None
                            else int(left_context_frames)
                        ),
                    },
                    left_context_frames=left_context_frames,
                )
                previous_generated_frames = int(generated_so_far.shape[1])
                yield audio
        finally:
            close = getattr(code_chunks, "close", None)
            if close is not None:
                close()
            self._release_code_generation_runtime(last_code_chunk)

    def _generate_code_frames(
        self,
        prefill: TalkerPrefillOutputs,
        max_new_tokens: int,
        do_sample: bool | None,
        top_k: int | None,
        top_p: float | None,
        temperature: float | None,
        repetition_penalty: float | None,
        min_new_tokens: int,
        eos_token_id: int,
        rng: np.random.Generator,
        return_frame_embed: bool,
        chunk_frames: int | None,
        timing: GenerationTimer | None = None,
        release_runtime_state: bool = False,
    ):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if chunk_frames is not None and chunk_frames <= 0:
            raise ValueError("chunk_frames must be positive")

        # _generate_code_frames 是完整 prompt 路径的自回归主循环。
        # chunk_frames=None 时一次性返回所有 codec；否则每攒够 chunk_frames 帧就 yield。
        do_sample, top_k, top_p, temperature, repetition_penalty = self._resolve_generation_options(
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
        )
        max_codec_frames = max(int(max_new_tokens) - 1, 1)
        generated_first_tokens: list[int] = []
        all_frames: list[np.ndarray] = []
        chunk_buffer: list[np.ndarray] = []
        logits = prefill.logits
        last_step: FrameDecodeStepOutputs | None = None
        stopped = False
        stop_reason = "max_new_tokens"

        for generation_step in range(max_codec_frames):
            start = time.perf_counter()
            # 主 codec codebook 的第一个 token 由 talker logits 采样得到；
            # 其它 codebook token 由 sub_talker_sample 根据 first_token/hidden/text_embed 补齐。
            first_token = self._sample_first_token(
                logits=logits,
                generated_first_tokens=generated_first_tokens,
                eos_token_id=eos_token_id,
                min_new_tokens=min_new_tokens,
                do_sample=do_sample,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                rng=rng,
            )
            if timing is not None:
                timing.add("main_token_sample", time.perf_counter() - start)

            if first_token == eos_token_id:
                stopped = True
                stop_reason = "eos"
                break

            start = time.perf_counter()
            # 第一帧使用 prefill 的 hidden/KV；之后每一帧都复用上一帧返回的 KV cache。
            # 当前实现没有 sliding window，past_key_values 会随着生成帧数持续增长。
            if generation_step == 0:
                step = self.run_frame_decode_from_prefill(
                    prefill=prefill,
                    first_token=first_token,
                    generation_step=generation_step,
                    rng=rng,
                    return_frame_embed=return_frame_embed,
                    timing=timing,
                )
            else:
                if last_step is None:
                    raise RuntimeError("missing previous frame decode state")
                previous_step = last_step
                step = self.run_next_frame_decode(
                    previous=previous_step,
                    prompt=prefill.prompt, 
                    first_token=first_token,
                    generation_step=generation_step,
                    rng=rng,
                    return_frame_embed=return_frame_embed,
                    timing=timing,
                )
                if release_runtime_state:
                    self._release_frame_decode_step_runtime(previous_step)
            if timing is not None:
                timing.add("frame_decode", time.perf_counter() - start)

            frame = np.asarray(step.codebook_tokens, dtype=np.int64)
            all_frames.append(frame)
            chunk_buffer.append(frame)
            generated_first_tokens.append(first_token)
            logits = step.logits
            if release_runtime_state and generation_step == 0:
                self._release_prefill_runtime(prefill)
            last_step = step

            if chunk_frames is not None and len(chunk_buffer) >= chunk_frames:
                # 这里只切 codec，不做音频 decode；音频分块由
                # iter_audio_chunks_from_prompt 负责。
                yield self._code_generation_output(
                    frames=chunk_buffer,
                    stopped=False,
                    stop_reason="chunk",
                    prefill=prefill,
                    last_step=last_step,
                    metadata={
                        "generated_frames_total": len(all_frames),
                        "chunk_frames": len(chunk_buffer),
                        "max_codec_frames": int(max_codec_frames),
                    },
                )
                chunk_buffer = []

        if chunk_frames is not None:
            if chunk_buffer or stopped or not all_frames or stop_reason == "max_new_tokens":
                yield self._code_generation_output(
                    frames=chunk_buffer,
                    stopped=stopped,
                    stop_reason=stop_reason,
                    prefill=prefill,
                    last_step=last_step,
                    metadata={
                        "generated_frames_total": len(all_frames),
                        "chunk_frames": len(chunk_buffer),
                        "max_codec_frames": int(max_codec_frames),
                    },
                )
            return

        yield self._code_generation_output(
            frames=all_frames,
            stopped=stopped,
            stop_reason=stop_reason,
            prefill=prefill,
            last_step=last_step,
            metadata={
                "generated_first_tokens": np.asarray(generated_first_tokens, dtype=np.int64),
                "eos_token_id": int(eos_token_id),
                "min_new_tokens": int(min_new_tokens),
                "max_codec_frames": int(max_codec_frames),
            },
        )

    def _sample_first_token(
        self,
        logits: np.ndarray,
        generated_first_tokens: list[int],
        eos_token_id: int,
        min_new_tokens: int,
        do_sample: bool,
        top_k: int,
        top_p: float,
        temperature: float,
        repetition_penalty: float,
        rng: np.random.Generator,
        suppress_eos: bool = False,
    ) -> int:
        scores = np.asarray(logits, dtype=np.float32).reshape(-1).copy()
        if repetition_penalty is not None and repetition_penalty != 1.0:
            scores = apply_repetition_penalty(scores, generated_first_tokens, repetition_penalty)
        suppress_tokens = self._suppressed_main_codec_tokens(eos_token_id)
        scores[suppress_tokens] = -np.inf
        if suppress_eos or len(generated_first_tokens) < int(min_new_tokens):
            scores[eos_token_id] = -np.inf
        return sample_token(
            scores,
            rng,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
        )

    def _code_generation_output(
        self,
        frames: list[np.ndarray],
        stopped: bool,
        stop_reason: str,
        prefill: TalkerPrefillOutputs,
        last_step: FrameDecodeStepOutputs | None,
        metadata: dict[str, Any] | None = None,
    ) -> CodeGenerationOutputs:
        if frames:
            codes = np.concatenate(frames, axis=0)
            if codes.ndim == 2:
                codes = codes[None, :, :]
        else:
            codes = np.zeros((1, 0, int(self.prompt_builder.talker_config["num_code_groups"])), dtype=np.int64)
        return CodeGenerationOutputs(
            codes=codes.astype(np.int64, copy=False),
            stopped=bool(stopped),
            stop_reason=str(stop_reason),
            generated_frames=int(codes.shape[1]),
            prefill=prefill,
            last_step=last_step,
            metadata=metadata or {},
        )

    def _empty_audio_generation_output(
        self,
        codes: np.ndarray,
        context_frames: int,
        stopped: bool,
        stop_reason: str,
        code_generation: CodeGenerationOutputs | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AudioGenerationOutputs:
        return AudioGenerationOutputs(
            audio=np.zeros((0,), dtype=np.float32),
            sample_rate=int(self.audio_sample_rate),
            lengths=np.array([[0]], dtype=np.int64),
            codes=self._prepare_audio_codes(codes),
            context_frames=int(context_frames),
            generated_frames=0,
            stopped=bool(stopped),
            stop_reason=str(stop_reason),
            code_generation=code_generation,
            metadata={
                "tokenizer_decode_path": str(self._tokenizer_decode_path()),
                "decode_upsample_rate": int(self.decode_upsample_rate),
                **(metadata or {}),
            },
        )

    def _codes_for_audio_decode(
        self,
        generated_codes: np.ndarray,
        prompt: PromptInputs | None = None,
        ref_code: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int]:
        generated_codes = self._prepare_audio_codes(generated_codes)
        reference_codes = self._reference_codes_for_audio_decode(prompt=prompt, ref_code=ref_code)
        if reference_codes is None:
            return generated_codes, 0

        reference_codes = self._prepare_audio_codes(reference_codes)
        if reference_codes.shape[0] != generated_codes.shape[0]:
            raise ValueError(
                "reference code batch mismatch: "
                f"ref batch={reference_codes.shape[0]}, generated batch={generated_codes.shape[0]}"
            )
        audio_codes = np.concatenate([reference_codes, generated_codes], axis=1)
        return audio_codes, int(reference_codes.shape[1])

    @staticmethod
    def _reference_codes_for_audio_decode(
        prompt: PromptInputs | None = None,
        ref_code: np.ndarray | None = None,
    ) -> np.ndarray | None:
        if ref_code is not None:
            return np.asarray(ref_code, dtype=np.int64)
        if prompt is None:
            return None
        decode_context_code = prompt.metadata.get("decode_context_code")
        if decode_context_code is not None:
            return np.asarray(decode_context_code, dtype=np.int64)
        metadata_ref_code = prompt.metadata.get("ref_code")
        if metadata_ref_code is None:
            return None
        return np.asarray(metadata_ref_code, dtype=np.int64)

    def _prepare_audio_codes(self, codes: np.ndarray | CodeGenerationOutputs) -> np.ndarray:
        if isinstance(codes, CodeGenerationOutputs):
            codes = codes.codes
        codes = np.asarray(codes, dtype=np.int64)
        if codes.ndim == 2:
            codes = codes[None, :, :]
        if codes.ndim != 3:
            raise ValueError(f"audio codes must have shape [T,16] or [1,T,16], got {codes.shape}")
        if codes.shape[0] != 1:
            raise NotImplementedError(f"audio decode currently supports batch_size=1, got {codes.shape[0]}")
        expected_groups = self._num_code_groups()
        if codes.shape[2] != expected_groups:
            raise ValueError(f"audio codes codebook count mismatch: expected {expected_groups}, got {codes.shape[2]}")
        return np.ascontiguousarray(codes)

    def _num_code_groups(self) -> int:
        if self.prompt_builder is not None:
            return int(self.prompt_builder.talker_config["num_code_groups"])
        return 16

    @staticmethod
    def _resolve_rng(rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
        if rng is not None:
            return rng
        return np.random.default_rng(seed)

    @staticmethod
    def _iter_text_delta_stream(session, text_deltas):
        # 三类流式入口共享同一段调度：逐段推入文本 delta，最后统一 end_text。
        deltas = (text_deltas,) if isinstance(text_deltas, str) else text_deltas
        for delta in deltas:
            yield from session.push_text_iter(delta)
        yield from session.end_text_iter()

    def _codec_eos_token_id(self, eos_token_id: int | None = None) -> int:
        if eos_token_id is not None:
            return int(eos_token_id)
        return int(self.prompt_builder.talker_config["codec_eos_token_id"])

    def _suppressed_main_codec_tokens(self, eos_token_id: int) -> np.ndarray:
        cached = self._suppressed_main_codec_tokens_cache.get(int(eos_token_id))
        if cached is not None:
            return cached
        vocab_size = int(self.prompt_builder.talker_config["vocab_size"])
        mask_tail = int(self.prompt_builder.talker_config.get("first_codebook_mask_tail", 1024))
        start = max(0, vocab_size - mask_tail)
        tokens = np.arange(start, vocab_size, dtype=np.int64)
        suppressed = tokens[tokens != int(eos_token_id)]
        self._suppressed_main_codec_tokens_cache[int(eos_token_id)] = suppressed
        return suppressed

    def _generation_config_value(self, key: str, default: Any) -> Any:
        if self.prompt_builder is None:
            return default
        return self.prompt_builder.config.get(key, default)

    def _resolve_generation_options(
        self,
        do_sample: bool | None,
        top_k: int | None,
        top_p: float | None,
        temperature: float | None,
        repetition_penalty: float | None,
    ) -> tuple[bool, int, float, float, float]:
        return (
            bool(self._generation_config_value("do_sample", True) if do_sample is None else do_sample),
            int(self._generation_config_value("top_k", 50) if top_k is None else top_k),
            float(self._generation_config_value("top_p", 1.0) if top_p is None else top_p),
            float(self._generation_config_value("temperature", 0.9) if temperature is None else temperature),
            float(
                self._generation_config_value("repetition_penalty", 1.05)
                if repetition_penalty is None
                else repetition_penalty
            ),
        )

    def _make_sub_talker_sample_feed(
        self,
        first_token: int | np.ndarray,
        last_hidden: Any,
        text_embed: np.ndarray,
        residual_random_u: np.ndarray,
    ) -> dict[str, Any]:
        first_token_array = np.asarray(first_token, dtype=np.int64).reshape(-1)
        last_hidden_shape = self._value_shape(last_hidden)
        if len(last_hidden_shape) != 3 or last_hidden_shape[1] != 1:
            raise ValueError(
                "sub_talker_sample expects last_hidden to be the final token only, "
                f"shape [batch, 1, hidden], got {last_hidden_shape}."
            )
        batch_size = last_hidden_shape[0]
        if first_token_array.shape[0] == 1 and batch_size != 1:
            first_token_array = np.full((batch_size,), int(first_token_array[0]), dtype=np.int64)
        if first_token_array.shape[0] != batch_size:
            raise ValueError(f"first_token batch mismatch: got {first_token_array.shape[0]}, expected {batch_size}")
        residual_random_u = np.asarray(residual_random_u, dtype=np.float32)
        expected_random_shape = (batch_size, self._num_code_groups() - 1)
        if residual_random_u.shape != expected_random_shape:
            raise ValueError(
                f"residual_random_u must have shape {expected_random_shape}, got {residual_random_u.shape}"
            )
        return {
            "first_token": np.ascontiguousarray(first_token_array),
            "last_hidden": last_hidden,
            "text_embed": np.ascontiguousarray(np.asarray(text_embed, dtype=self.dtype)),
            "residual_random_u": np.ascontiguousarray(residual_random_u),
        }

    def _make_talker_core_decode_feed(
        self,
        decode_embed: Any,
        past_key_values: tuple[tuple[Any, Any], ...],
    ) -> dict[str, Any]:
        decode_embed_shape = self._value_shape(decode_embed)
        if len(decode_embed_shape) != 3 or decode_embed_shape[1] != 1:
            raise ValueError(
                "talker_core decode expects decode_embed shape [batch, 1, hidden], "
                f"got {decode_embed_shape}."
        )
        batch_size = decode_embed_shape[0]
        past_len = self._past_kv_length(past_key_values)
        feed: dict[str, Any] = {
            "inputs_embeds": decode_embed,
            "attention_mask": self._decode_exact_attention_mask(batch_size=batch_size, past_len=past_len),
            "cache_position": self._decode_cache_position(past_len),
        }
        for layer_id, (key, value) in enumerate(past_key_values):
            feed[f"past_key_{layer_id}"] = key
            feed[f"past_value_{layer_id}"] = value
        return feed

    def _decode_exact_attention_mask(self, batch_size: int, past_len: int) -> np.ndarray:
        key = (int(batch_size), int(past_len))
        cached = self._decode_exact_attention_mask_cache.get(key)
        if cached is None:
            cached = _build_exact_talker_core_attention_mask(
                attention_mask=np.ones((int(batch_size), int(past_len) + 1), dtype=np.int64),
                cache_position=self._decode_cache_position(past_len),
                dtype=self._talker_core_attention_mask_dtype(),
            )
            self._decode_exact_attention_mask_cache[key] = cached
        return cached

    def _decode_cache_position(self, past_len: int) -> np.ndarray:
        past_len = int(past_len)
        cached = self._decode_cache_position_cache.get(past_len)
        if cached is None:
            cached = np.array([past_len], dtype=np.int64)
            self._decode_cache_position_cache[past_len] = cached
        return cached

    @staticmethod
    def _value_shape(value: Any) -> tuple[int, ...]:
        shape = getattr(value, "shape", None)
        if callable(shape):
            return tuple(int(dim) for dim in shape())
        if shape is not None:
            return tuple(int(dim) for dim in shape)
        return tuple(int(dim) for dim in np.asarray(value).shape)

    @classmethod
    def _past_kv_length(cls, past_key_values: tuple[tuple[Any, Any], ...]) -> int:
        if not past_key_values:
            raise ValueError("past_key_values must not be empty")
        return int(cls._value_shape(past_key_values[0][0])[2])

    def _empty_past_key_values(self, batch_size: int) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        if self.prompt_builder is None:
            raise RuntimeError("prompt_builder is required to build empty talker_core KV inputs")
        config = self.prompt_builder.talker_config
        num_layers = int(config["num_hidden_layers"])
        num_kv_heads = int(config.get("num_key_value_heads", config["num_attention_heads"]))
        head_dim = int(config.get("head_dim", int(config["hidden_size"]) // int(config["num_attention_heads"])))
        shape = (int(batch_size), num_kv_heads, 0, head_dim)
        return tuple(
            (
                np.zeros(shape, dtype=self.dtype),
                np.zeros(shape, dtype=self.dtype),
            )
            for _ in range(num_layers)
        )

    @staticmethod
    def _release_prefill_runtime(prefill: TalkerPrefillOutputs | None) -> None:
        if prefill is None:
            return
        prefill.last_hidden = None
        prefill.past_key_values = ()
        prefill.raw_outputs.clear()

    @staticmethod
    def _release_frame_decode_step_runtime(step: FrameDecodeStepOutputs | None) -> None:
        if step is None:
            return
        step.last_hidden = None
        step.frame_embed = None
        step.past_key_values = ()
        step.raw_outputs.clear()

    def _release_code_generation_runtime(self, generation: CodeGenerationOutputs | None) -> None:
        if generation is None:
            return
        self._release_prefill_runtime(generation.prefill)
        self._release_frame_decode_step_runtime(generation.last_step)


class StreamingTextBuffer:
    """把外部传入的文本 delta 合并成适合 TTS 消费的小段。

    流式接口可能每次只收到几个字，也可能一次收到一长段。TTS 侧不适合逐字启动
    prompt/embedding，因此这里先缓存文本：达到 min_chars 后优先在标点处切分，
    如果一直没有标点，则超过 max_chars 后强制切一段，避免首包等待太久。
    coarse 粒度只把句末标点作为正常边界，弱标点仅作为 max_chars 兜底。
    """

    _split_pattern = re.compile(r"[。！？!?\.\u2026]\s*|[;；,，]\s*|\n")
    _strong_split_pattern = re.compile(r"[。！？!?\.\u2026]+\s*|\n")
    _weak_split_pattern = re.compile(r"[;；,，、:：]\s*")

    def __init__(
        self,
        min_chars: int = DEFAULT_MIN_TEXT_CHUNK_CHARS,
        max_chars: int = DEFAULT_MAX_TEXT_CHUNK_CHARS,
        granularity: str = "default",
    ) -> None:
        self.min_chars = int(min_chars)
        self.max_chars = int(max_chars)
        self.granularity = str(granularity).strip().lower()
        if self.min_chars <= 0:
            raise ValueError("min_chars must be positive")
        if self.max_chars < self.min_chars:
            raise ValueError("max_chars must be greater than or equal to min_chars")
        if self.granularity not in {"default", "coarse"}:
            raise ValueError("granularity must be 'default' or 'coarse'")
        self._cache = ""

    def push(self, text_fragment: str) -> list[str]:
        # 普通 push 不强制吐出尾巴，只有达到标点/长度阈值才返回 segment。
        self._cache += str(text_fragment or "")
        return self._extract(force=False)

    def finish(self) -> list[str]:
        # 输入结束时必须把缓存里的尾巴全部吐出来，即使长度不到 min_chars。
        return self._extract(force=True)

    def _extract(self, force: bool) -> list[str]:
        if force:
            tail = self._cache
            self._cache = ""
            return [tail] if tail else []

        segments: list[str] = []
        while self._cache:
            cut_idx = None
            if len(self._cache) >= self.min_chars:
                # default 保持原行为：所有标点按出现顺序等价处理。coarse 只把句末
                # 标点和换行作为正常边界，弱标点仅在达到最大长度后用于兜底。
                pattern = (
                    self._strong_split_pattern
                    if self.granularity == "coarse"
                    else self._split_pattern
                )
                search_text = (
                    self._cache[: self.max_chars]
                    if self.granularity == "coarse" and len(self._cache) >= self.max_chars
                    else self._cache
                )
                for match in pattern.finditer(search_text):
                    if match.end() >= self.min_chars:
                        cut_idx = match.end()
                        break
            if cut_idx is None and len(self._cache) >= self.max_chars:
                if self.granularity == "coarse":
                    window = self._cache[: self.max_chars]
                    weak_matches = [
                        match
                        for match in self._weak_split_pattern.finditer(window)
                        if match.end() >= self.min_chars
                    ]
                    if weak_matches:
                        cut_idx = weak_matches[-1].end()
                    else:
                        space_idx = window.rfind(" ")
                        cut_idx = (
                            space_idx + 1
                            if space_idx + 1 >= self.min_chars
                            else self.max_chars
                        )
                else:
                    # default 保持原有英文空格兜底行为。
                    space_idx = self._cache.rfind(" ")
                    cut_idx = space_idx + 1 if space_idx > 0 else self.max_chars
            if cut_idx is None:
                break
            segments.append(self._cache[:cut_idx])
            self._cache = self._cache[cut_idx:]
        return segments


class FixedAnchorSegmentStreamingSession:
    """固定 voice anchor 加有限正文历史的分段流式会话。

    session 第一次收到文本时，先用固定 ``anchor_text`` 生成一次 codec codes。
    这次 bootstrap 只运行 talker codec 生成，不进行音频解码，也不会向调用方
    产出音频。之后每个正文 segment 都重新构建完整 prompt、独立 prefill 并生成
    到 codec EOS。已完成的正文 ``text + codec`` 会作为短期历史写入下一段 prompt；
    正文 codec 历史在新 segment 到来前超过阈值时整体清空，固定 anchor 永不清空。
    """

    stream_debug_prefix = "conditioned_segment"
    stream_debug_mode = "fixed_anchor_rolling_history_segment_prompt"
    init_debug_prefix: str | None = None

    def __init__(
        self,
        model: "Qwen3TTSOnnxModelBase",
        language: str = "auto",
        max_new_tokens: int = 2048,
        do_sample: bool | None = True,
        top_k: int | None = 50,
        top_p: float | None = 1.0,
        temperature: float | None = 0.9,
        repetition_penalty: float | None = 1.05,
        min_new_tokens: int = 2,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = 1234,
        audio_chunk_frames: int = DEFAULT_STREAM_AUDIO_CHUNK_FRAMES,
        left_context_frames: int = 25,
        min_text_chunk_chars: int = DEFAULT_MIN_TEXT_CHUNK_CHARS,
        max_text_chunk_chars: int = DEFAULT_MAX_TEXT_CHUNK_CHARS,
        segment_granularity: str = "default",
        debug_stream: bool = DEFAULT_STREAM_DEBUG,
        debug_stream_summary: bool = False,
        debug_stream_every_n: int = 5,
        anchor_text: str = DEFAULT_STREAM_ANCHOR_TEXT,
        anchor_seed: int | None = 1234,
        cache_anchor: bool = True,
        max_history_code_frames: int = DEFAULT_STREAM_HISTORY_CODE_FRAMES,
        **_: Any,
    ) -> None:
        self.model = model
        self.language = language
        self.max_new_tokens = int(max_new_tokens)
        self.do_sample = do_sample
        self.top_k = top_k
        self.top_p = top_p
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.min_new_tokens = int(min_new_tokens)
        self.eos_token_id = eos_token_id
        self.rng = model._resolve_rng(rng=rng, seed=seed)
        self.audio_chunk_frames = int(audio_chunk_frames)
        self.left_context_frames = int(left_context_frames)
        if self.audio_chunk_frames <= 0:
            raise ValueError("audio_chunk_frames must be positive")
        if self.left_context_frames < 0:
            raise ValueError("left_context_frames must be non-negative")
        self.text_buffer = StreamingTextBuffer(
            min_chars=min_text_chunk_chars,
            max_chars=max_text_chunk_chars,
            granularity=segment_granularity,
        )
        self.debug_stream = bool(debug_stream)
        self.debug_stream_summary = bool(debug_stream_summary)
        self.debug_stream_every_n = max(1, int(debug_stream_every_n))
        self.anchor_text = str(anchor_text or "").strip()
        if not self.anchor_text:
            raise ValueError("anchor_text must not be empty for fixed-anchor streaming")
        self.anchor_seed = anchor_seed
        self.cache_anchor = bool(cache_anchor)
        self._anchor_cache_hit = False
        self._anchor_cache_key_resolved = False
        self._resolved_anchor_cache_key: Any | None = None
        self.max_history_code_frames = int(max_history_code_frames)
        if self.max_history_code_frames < 0:
            raise ValueError("max_history_code_frames must be non-negative")
        self._voice_anchor_code: np.ndarray | None = None
        self._history_text_segments: list[str] = []
        self._history_code_chunks: list[np.ndarray] = []
        self._history_code_frames = 0
        self._history_reset_count = 0
        self._preparing_anchor = False
        self._ended = False
        self._segment_index = 0

        if self.debug_stream:
            init_extra = self._init_debug_extra()
            init_extra_text = "".join(f" {key}={value!r}" for key, value in init_extra.items())
            debug_prefix = self.init_debug_prefix or self.stream_debug_prefix
            print(
                f"[stream-debug][{debug_prefix}.init] "
                f"mode={self.stream_debug_mode} "
                f"{init_extra_text} "
                f"anchor_text={self.anchor_text!r} "
                f"anchor_seed={self.anchor_seed!r} "
                f"cache_anchor={self.cache_anchor} "
                f"max_history_code_frames={self.max_history_code_frames} "
                f"audio_chunk_frames={self.audio_chunk_frames} "
                f"left_context_frames={self.left_context_frames}",
                flush=True,
            )
        if self.debug_stream_summary:
            init_extra = self._init_debug_extra()
            debug_prefix = self.init_debug_prefix or self.stream_debug_prefix
            print(
                f"[stream-summary][{debug_prefix}.init] "
                f"mode={self.stream_debug_mode} "
                f"anchor_text={self.anchor_text!r} "
                f"anchor_seed={self.anchor_seed!r} "
                f"cache_anchor={self.cache_anchor} "
                f"max_history_code_frames={self.max_history_code_frames} "
                f"audio_chunk_frames={self.audio_chunk_frames} "
                f"left_context_frames={self.left_context_frames} "
                f"debug_stream_every_n={int(self.debug_stream_every_n)} "
                f"extra={init_extra}",
                flush=True,
            )

    @property
    def sample_rate(self) -> int:
        return int(self.model.audio_sample_rate)

    @property
    def is_finished(self) -> bool:
        return self._ended

    @property
    def anchor_cache_hit(self) -> bool:
        return bool(self._anchor_cache_hit)

    def push_text(self, text_fragment: str) -> list[AudioGenerationOutputs]:
        return list(self.push_text_iter(text_fragment))

    def push_text_iter(self, text_fragment: str):
        if self._ended:
            raise RuntimeError("Cannot push text after end_text() has been called.")
        if text_fragment:
            self.prepare_anchor()
        for segment in self.text_buffer.push(text_fragment):
            yield from self._generate_segment_iter(segment=segment, source="text")

    def end_text(self) -> list[AudioGenerationOutputs]:
        return list(self.end_text_iter())

    def end_text_iter(self):
        if not self._ended:
            tail = "".join(self.text_buffer.finish())
            if tail:
                self.prepare_anchor()
                yield from self._generate_segment_iter(segment=tail, source="tail")
            self._ended = True

    @property
    def history_code_frames(self) -> int:
        return int(self._history_code_frames)

    @property
    def history_segment_count(self) -> int:
        return len(self._history_text_segments)

    @property
    def history_text(self) -> str:
        return "".join(self._history_text_segments)

    def _build_segment_prompt(
        self,
        segment: str,
        anchor_text: str,
        anchor_code: np.ndarray | None,
    ) -> PromptInputs:
        raise NotImplementedError

    def _build_anchor_prompt(self) -> PromptInputs:
        return self._build_segment_prompt(
            segment=self.anchor_text,
            anchor_text="",
            anchor_code=None,
        )

    def _anchor_cache_condition_key(self) -> Any | None:
        return None

    def _anchor_cache_key(self) -> Any | None:
        if self._anchor_cache_key_resolved:
            return self._resolved_anchor_cache_key
        # anchor_seed=None 表示每次随机生成，不能安全复用旧 anchor。
        if not self.cache_anchor or self.anchor_seed is None:
            self._anchor_cache_key_resolved = True
            return None
        condition_key = self._anchor_cache_condition_key()
        if condition_key is None:
            self._anchor_cache_key_resolved = True
            return None
        self._resolved_anchor_cache_key = (
            "fixed_stream_anchor_v1",
            self.stream_debug_mode,
            condition_key,
            self.language,
            self.anchor_text,
            self.anchor_seed,
            self.max_new_tokens,
            self.do_sample,
            self.top_k,
            self.top_p,
            self.temperature,
            self.repetition_penalty,
            self.min_new_tokens,
            self.eos_token_id,
        )
        self._anchor_cache_key_resolved = True
        return self._resolved_anchor_cache_key

    def prepare_anchor(self) -> np.ndarray:
        """Generate this session's fixed codec anchor without decoding or yielding audio."""
        if self._voice_anchor_code is not None:
            return np.ascontiguousarray(self._voice_anchor_code.copy())
        if self._preparing_anchor:
            raise RuntimeError("fixed voice anchor preparation is already in progress")

        started_at = time.perf_counter()
        anchor_cache_key = self._anchor_cache_key()
        if anchor_cache_key is not None:
            cached_anchor = self.model._get_stream_anchor_cache(anchor_cache_key)
            if cached_anchor is not None:
                self._voice_anchor_code = cached_anchor
                self._anchor_cache_hit = True
                extra = {
                    "anchor_text": self.anchor_text,
                    "anchor_seed": self.anchor_seed,
                    "anchor_code_frames": int(self._voice_anchor_code.shape[1]),
                    "audio_decoded": False,
                    "anchor_cache_enabled": True,
                    "anchor_cache_hit": True,
                    "elapsed_seconds": float(time.perf_counter() - started_at),
                }
                self._print_segment_debug(
                    "anchor_ready", -1, "fixed_anchor", self.anchor_text, extra=extra
                )
                self._print_segment_summary(
                    "anchor_ready", -1, "fixed_anchor", self.anchor_text, extra=extra
                )
                return np.ascontiguousarray(self._voice_anchor_code.copy())

        self._preparing_anchor = True
        generation: CodeGenerationOutputs | None = None
        try:
            prompt = self._build_anchor_prompt()
            prompt.metadata["debug_tts_segment"] = {
                "segment_index": -1,
                "segment_source": "fixed_anchor",
                "segment_chars": int(len(self.anchor_text)),
                "segment_preview": self._segment_preview(self.anchor_text),
            }
            generation = self.model.generate_codes_from_prompt(
                prompt=prompt,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.do_sample,
                top_k=self.top_k,
                top_p=self.top_p,
                temperature=self.temperature,
                repetition_penalty=self.repetition_penalty,
                min_new_tokens=self.min_new_tokens,
                eos_token_id=self.eos_token_id,
                rng=None,
                seed=self.anchor_seed,
                release_runtime_state=True,
            )
            anchor_code = np.asarray(generation.codes, dtype=np.int64)
            if anchor_code.ndim == 2:
                anchor_code = anchor_code[None, :, :]
            if anchor_code.ndim != 3 or anchor_code.shape[1] <= 0:
                raise RuntimeError(
                    f"fixed voice anchor produced no codec frames: shape={anchor_code.shape}"
                )
            if not generation.stopped or generation.stop_reason != "eos":
                raise RuntimeError(
                    "fixed voice anchor must finish at codec EOS: "
                    f"stopped={generation.stopped}, stop_reason={generation.stop_reason!r}, "
                    f"generated_frames={anchor_code.shape[1]}"
                )
            self._voice_anchor_code = np.ascontiguousarray(anchor_code.copy())
        finally:
            self._preparing_anchor = False
            self.model._release_code_generation_runtime(generation)

        if anchor_cache_key is not None:
            self.model._put_stream_anchor_cache(anchor_cache_key, self._voice_anchor_code)
        self._anchor_cache_hit = False
        extra = {
            "anchor_text": self.anchor_text,
            "anchor_seed": self.anchor_seed,
            "anchor_code_frames": int(self._voice_anchor_code.shape[1]),
            "audio_decoded": False,
            "anchor_cache_enabled": anchor_cache_key is not None,
            "anchor_cache_hit": False,
            "elapsed_seconds": float(time.perf_counter() - started_at),
        }
        self._print_segment_debug("anchor_ready", -1, "fixed_anchor", self.anchor_text, extra=extra)
        self._print_segment_summary("anchor_ready", -1, "fixed_anchor", self.anchor_text, extra=extra)
        return np.ascontiguousarray(self._voice_anchor_code.copy())

    def _init_debug_extra(self) -> dict[str, Any]:
        return {}

    def _combined_anchor(self) -> tuple[str, np.ndarray | None]:
        self.prepare_anchor()
        return self.anchor_text, self._voice_anchor_code

    def _codes_2d(self, codes: np.ndarray, label: str) -> np.ndarray:
        codes = np.asarray(codes, dtype=np.int64)
        if codes.ndim == 3:
            if codes.shape[0] != 1:
                raise NotImplementedError(f"{label} batch_size must be 1, got {codes.shape[0]}")
            codes = codes[0]
        if codes.ndim != 2:
            raise ValueError(f"{label} must have shape [T, groups] or [1, T, groups], got {codes.shape}")
        expected_groups = self.model._num_code_groups()
        if codes.shape[1] != expected_groups:
            raise ValueError(
                f"{label} codebook count mismatch: expected {expected_groups}, got {codes.shape[1]}"
            )
        return np.ascontiguousarray(codes)

    def _clear_history(self, reason: str) -> dict[str, Any]:
        cleared_frames = int(self._history_code_frames)
        cleared_segments = len(self._history_text_segments)
        cleared_text_chars = sum(len(text) for text in self._history_text_segments)
        self._history_text_segments.clear()
        self._history_code_chunks.clear()
        self._history_code_frames = 0
        self._history_reset_count += 1
        return {
            "history_reset": True,
            "history_reset_reason": str(reason),
            "cleared_history_code_frames": cleared_frames,
            "cleared_history_segments": int(cleared_segments),
            "cleared_history_text_chars": int(cleared_text_chars),
            "history_reset_count": int(self._history_reset_count),
        }

    def _reset_history_before_segment_if_needed(self) -> dict[str, Any]:
        # 按约定允许当前累计值达到阈值；只有在新 segment 到达前发现已经
        # 严格超过阈值，才清空正文历史。固定 anchor 不参与这个计数。
        if self._history_code_frames <= self.max_history_code_frames:
            return {
                "history_reset": False,
                "history_reset_reason": "within_limit",
                "history_reset_count": int(self._history_reset_count),
            }
        return self._clear_history(reason="history_code_frames_exceeded")

    def _rolling_prompt_context(self) -> tuple[str, np.ndarray, dict[str, Any]]:
        fixed_text, fixed_code = self._combined_anchor()
        if fixed_code is None:
            raise RuntimeError("fixed voice anchor was not prepared")
        fixed_code_2d = self._codes_2d(fixed_code, "fixed anchor code")
        code_parts = [fixed_code_2d, *self._history_code_chunks]
        context_code = np.ascontiguousarray(np.concatenate(code_parts, axis=0))
        context_text = fixed_text + self.history_text
        return context_text, context_code, {
            "fixed_prompt_code_frames": int(fixed_code_2d.shape[0]),
            "history_code_frames_before": int(self._history_code_frames),
            "history_segment_count_before": int(self.history_segment_count),
            "history_text_chars_before": int(len(self.history_text)),
            "prompt_context_code_frames": int(context_code.shape[0]),
        }

    def _append_completed_segment_history(self, segment: str, codes: np.ndarray) -> None:
        segment = str(segment or "")
        codes_2d = self._codes_2d(codes, "generated segment codes")
        if not segment or codes_2d.shape[0] == 0:
            raise ValueError("completed history segment requires non-empty text and codec frames")
        self._history_text_segments.append(segment)
        self._history_code_chunks.append(codes_2d.copy())
        self._history_code_frames += int(codes_2d.shape[0])

    def _anchor_code_len(self, anchor_code: np.ndarray | None) -> int:
        if anchor_code is None:
            return 0
        if anchor_code.ndim == 3:
            return int(anchor_code.shape[1])
        if anchor_code.ndim == 2:
            return int(anchor_code.shape[0])
        return 0

    def _anchor_debug_summary(self) -> dict[str, Any]:
        return {
            "fixed_anchor": True,
            "anchor_ready": bool(self._voice_anchor_code is not None),
            "anchor_text": self.anchor_text,
            "anchor_seed": self.anchor_seed,
            "anchor_code_frames": self._anchor_code_len(self._voice_anchor_code),
            "anchor_audio_decoded": False,
            "anchor_cache_enabled": self._anchor_cache_key() is not None,
            "anchor_cache_hit": bool(self._anchor_cache_hit),
            "max_history_code_frames": int(self.max_history_code_frames),
            "history_code_frames": int(self._history_code_frames),
            "history_segment_count": int(self.history_segment_count),
            "history_reset_count": int(self._history_reset_count),
        }

    def _print_segment_debug(
        self,
        kind: str,
        segment_index: int,
        source: str,
        segment: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.debug_stream:
            return
        print(
            f"[stream-debug][{self.stream_debug_prefix}.{kind}] "
            f"segment_index={segment_index} "
            f"segment_source={source} "
            f"segment_text={segment!r} "
            f"fixed_anchor_ready={self._voice_anchor_code is not None} "
            f"extra={extra or {}}",
            flush=True,
        )

    def _segment_preview(self, segment: str, limit: int = 30) -> str:
        segment = str(segment or "").replace("\n", " ")
        return segment if len(segment) <= limit else segment[:limit] + "..."

    def _should_print_segment_summary(self, segment_index: int, source: str) -> bool:
        if not self.debug_stream_summary:
            return False
        return (
            int(segment_index) == 0
            or str(source) == "tail"
            or (int(segment_index) + 1) % int(self.debug_stream_every_n) == 0
        )

    def _print_segment_summary(
        self,
        kind: str,
        segment_index: int,
        source: str,
        segment: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self._should_print_segment_summary(segment_index, source):
            return
        print(
            f"[stream-summary][{self.stream_debug_prefix}.{kind}] "
            f"segment_index={segment_index} "
            f"segment_source={source} "
            f"segment_chars={len(str(segment or ''))} "
            f"segment_preview={self._segment_preview(segment)!r} "
            f"extra={extra or {}}",
            flush=True,
        )

    def _generate_segment_iter(self, segment: str, source: str):
        segment = str(segment or "")
        if not segment:
            return

        segment_index = self._segment_index
        self._segment_index += 1
        reset_extra = self._reset_history_before_segment_if_needed()
        anchor_text, anchor_code, context_extra = self._rolling_prompt_context()
        prompt = self._build_segment_prompt(
            segment=segment,
            anchor_text=anchor_text,
            anchor_code=anchor_code,
        )
        prompt.metadata["debug_tts_segment"] = {
            "segment_index": int(segment_index),
            "segment_source": str(source),
            "segment_chars": int(len(segment)),
            "segment_preview": self._segment_preview(segment),
        }
        begin_extra = {
            "new_prompt": True,
            "kv_cache_reused": False,
            "anchor_text_chars": int(len(anchor_text)),
            "anchor_code_frames": self._anchor_code_len(anchor_code),
            "inputs_embeds_shape": tuple(int(dim) for dim in prompt.inputs_embeds.shape),
            **reset_extra,
            **context_extra,
            **self._anchor_debug_summary(),
        }
        self._print_segment_debug(
            "begin",
            segment_index,
            source,
            segment,
            extra=begin_extra,
        )
        self._print_segment_summary(
            "prefill",
            segment_index,
            source,
            segment,
            extra=begin_extra,
        )

        audio_chunk_index = 0
        generated_frames = 0
        generated_code_chunks: list[np.ndarray] = []
        last_generation_stopped = False
        last_generation_stop_reason = "missing_generation_result"
        for output in self.model.iter_audio_chunks_from_prompt(
            prompt=prompt,
            max_new_tokens=self.max_new_tokens,
            chunk_frames=self.audio_chunk_frames,
            do_sample=self.do_sample,
            top_k=self.top_k,
            top_p=self.top_p,
            temperature=self.temperature,
            repetition_penalty=self.repetition_penalty,
            min_new_tokens=self.min_new_tokens,
            eos_token_id=self.eos_token_id,
            rng=self.rng,
            seed=None,
            left_context_frames=self.left_context_frames,
        ):
            generation = output.code_generation
            if generation is not None:
                chunk_codes = np.asarray(generation.codes, dtype=np.int64).reshape(
                    1, -1, self.model._num_code_groups()
                )
                if chunk_codes.shape[1] > 0:
                    generated_code_chunks.append(np.ascontiguousarray(chunk_codes[0].copy()))
                    generated_frames += int(chunk_codes.shape[1])
                last_generation_stopped = bool(generation.stopped)
                last_generation_stop_reason = str(generation.stop_reason)
            if not output.audio.size:
                continue
            output.metadata.update(
                {
                    "streaming": True,
                    "streaming_strategy": f"{self.stream_debug_prefix}_fixed_anchor_rolling_history_reprompt",
                    "segment_chunk_index": int(audio_chunk_index),
                    "segment_index": int(segment_index),
                    "segment_source": str(source),
                    "segment_text": segment,
                    "fixed_anchor_text": self.anchor_text,
                    "fixed_anchor_code_frames": self._anchor_code_len(self._voice_anchor_code),
                    "fixed_anchor_audio_emitted": False,
                    "max_history_code_frames": int(self.max_history_code_frames),
                    "history_code_frames_before": int(context_extra["history_code_frames_before"]),
                    "history_segment_count_before": int(context_extra["history_segment_count_before"]),
                    "history_reset_before_segment": bool(reset_extra["history_reset"]),
                    "prompt_context_code_frames": int(context_extra["prompt_context_code_frames"]),
                    "new_prompt": True,
                    "kv_cache_reused": False,
                }
            )
            audio_chunk_index += 1
            yield output

        history_update: dict[str, Any]
        if (
            generated_frames > 0
            and last_generation_stopped
            and last_generation_stop_reason == "eos"
        ):
            completed_codes = np.ascontiguousarray(np.concatenate(generated_code_chunks, axis=0))
            self._append_completed_segment_history(segment=segment, codes=completed_codes)
            history_update = {
                "history_appended": True,
                "history_update_reason": "segment_completed_at_eos",
                "history_code_frames_after": int(self._history_code_frames),
                "history_segment_count_after": int(self.history_segment_count),
                "history_text_chars_after": int(len(self.history_text)),
            }
        else:
            incomplete_reset = self._clear_history(
                reason=f"segment_not_complete:{last_generation_stop_reason}"
            )
            history_update = {
                "history_appended": False,
                "history_update_reason": "segment_not_complete",
                "segment_stopped": bool(last_generation_stopped),
                "segment_stop_reason": str(last_generation_stop_reason),
                "history_code_frames_after": 0,
                "history_segment_count_after": 0,
                **incomplete_reset,
            }

        end_extra = {
            "generated_frames": int(generated_frames),
            "audio_chunk_count": int(audio_chunk_index),
            "fixed_anchor_unchanged": True,
            "next_segment_will_reprompt": True,
            **history_update,
            **self._anchor_debug_summary(),
        }
        self._print_segment_debug(
            "end",
            segment_index,
            source,
            segment,
            extra=end_extra,
        )
        self._print_segment_summary(
            "result",
            segment_index,
            source,
            segment,
            extra=end_extra,
        )

class VoiceCloneEmbeddingSegmentStreamingSession(FixedAnchorSegmentStreamingSession):
    """Base speaker-embedding mode with fixed anchor and rolling body history."""

    stream_debug_prefix = "embedding_segment"
    init_debug_prefix = "embedding_session"
    stream_debug_mode = "base_speaker_embedding_fixed_anchor_rolling_history_segment_prompt"

    def __init__(
        self,
        model: "BaseQwen3TTSOnnxModel",
        ref_audio: str | Path | tuple[np.ndarray, int],
        ref_text: Optional[str],
        language: str = "auto",
        prepared_reference: VoiceCloneReference | None = None,
        **kwargs: Any,
    ) -> None:
        self.ref_audio = ref_audio
        self.ref_text = ref_text or ""
        if prepared_reference is None:
            prompt_builder = model.prompt_builder
            audio_key = prompt_builder._reference_audio_cache_key(ref_audio)
            audio, sr = prompt_builder._load_reference_audio_cached(ref_audio, audio_key)
            self._speaker_embedding = prompt_builder._encode_speaker_embedding_cached(audio_key, audio, sr)
            self._prepared_reference_used = False
        else:
            self.ref_text = prepared_reference.ref_text
            self._speaker_embedding = prepared_reference.speaker_embedding
            self._prepared_reference_used = True
        super().__init__(model=model, language=language, **kwargs)

    def _init_debug_extra(self) -> dict[str, Any]:
        return {
            "reference_mode": "speaker_embedding_only",
            "speaker_embedding_shape": tuple(int(dim) for dim in self._speaker_embedding.shape),
            "prepared_reference_used": bool(self._prepared_reference_used),
        }

    def _anchor_cache_condition_key(self) -> Any:
        return (
            "speaker_embedding",
            _array_fingerprint(self._speaker_embedding),
        )

    def _build_segment_prompt(
        self,
        segment: str,
        anchor_text: str,
        anchor_code: np.ndarray | None,
    ) -> PromptInputs:
        return self.model.prompt_builder.build_embedding_segment(
            text=segment,
            language=self.language,
            ref_spk_embedding=self._speaker_embedding,
            anchor_text=anchor_text,
            anchor_code=anchor_code,
        )

class VoiceCloneIclSegmentStreamingSession(FixedAnchorSegmentStreamingSession):
    """Base ref-code ICL 的固定 voice anchor 加滚动正文历史会话。"""

    stream_debug_prefix = "icl_segment"
    init_debug_prefix = "icl_session"
    stream_debug_mode = "base_ref_code_icl_fixed_anchor_rolling_history_segment_prompt"

    def __init__(
        self,
        model: "BaseQwen3TTSOnnxModel",
        ref_audio: str | Path | tuple[np.ndarray, int],
        ref_text: Optional[str],
        language: str = "auto",
        max_new_tokens: int = 2048,
        do_sample: bool | None = True,
        top_k: int | None = 50,
        top_p: float | None = 1.0,
        temperature: float | None = 0.9,
        repetition_penalty: float | None = 1,
        min_new_tokens: int = 2,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = 1234,
        min_text_chunk_chars: int = DEFAULT_MIN_TEXT_CHUNK_CHARS,
        max_text_chunk_chars: int = DEFAULT_MAX_TEXT_CHUNK_CHARS,
        debug_stream: bool = DEFAULT_STREAM_DEBUG,
        prepared_reference: VoiceCloneReference | None = None,
        **kwargs: Any,
    ) -> None:
        self.ref_audio = ref_audio
        if prepared_reference is None:
            self.ref_text = ref_text or ""
            prompt_builder = model.prompt_builder
            audio_key = prompt_builder._reference_audio_cache_key(ref_audio)
            audio, sr = prompt_builder._load_reference_audio_cached(ref_audio, audio_key)
            self._ref_code = prompt_builder._encode_reference_audio_cached(audio_key, audio, sr)
            self._speaker_embedding = prompt_builder._encode_speaker_embedding_cached(audio_key, audio, sr)
            self._prepared_reference_used = False
        else:
            self.ref_text = prepared_reference.ref_text
            self._ref_code = prepared_reference.ref_code
            self._speaker_embedding = prepared_reference.speaker_embedding
            self._prepared_reference_used = True
        super().__init__(
            model=model,
            language=language,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            rng=rng,
            seed=seed,
            min_text_chunk_chars=min_text_chunk_chars,
            max_text_chunk_chars=max_text_chunk_chars,
            debug_stream=debug_stream,
            **kwargs,
        )

    def _init_debug_extra(self) -> dict[str, Any]:
        return {
            "ref_text": self.ref_text,
            "ref_code_len": int(self._ref_code.shape[0]),
            "prepared_reference_used": bool(self._prepared_reference_used),
        }

    def _anchor_cache_condition_key(self) -> Any:
        return (
            "ref_code_icl",
            self.ref_text,
            _array_fingerprint(self._ref_code),
            _array_fingerprint(self._speaker_embedding),
        )

    def _combined_anchor(self) -> tuple[str, np.ndarray]:
        anchor_text, anchor_code = super()._combined_anchor()
        if anchor_code is None:
            raise RuntimeError("fixed voice anchor was not prepared")
        generated_anchor = np.asarray(anchor_code, dtype=np.int64).reshape(
            -1, self.model._num_code_groups()
        )
        return anchor_text, np.concatenate([self._ref_code, generated_anchor], axis=0)

    def _anchor_debug_summary(self) -> dict[str, Any]:
        return {
            "base_ref_code_len": int(self._ref_code.shape[0]),
            **super()._anchor_debug_summary(),
        }

    def _build_segment_prompt(
        self,
        segment: str,
        anchor_text: str,
        anchor_code: np.ndarray | None,
    ) -> PromptInputs:
        if anchor_code is None:
            anchor_code = self._ref_code
        return self.model.prompt_builder.build(
            text=segment,
            language=self.language,
            ref_text=self.ref_text + anchor_text,
            ref_code=anchor_code,
            ref_spk_embedding=self._speaker_embedding,
            x_vector_only_mode=False,
            non_streaming_mode=True,
        )

class BaseQwen3TTSOnnxModel(Qwen3TTSOnnxModelBase):
    """Base voice-clone ONNX model path: prompt construction + talker prefill."""

    prompt_builder_cls = BaseVoiceClonePromptBuilder

    def build_clone_prompt(
        self,
        text: str,
        language: str = "auto",
        ref_text: Optional[str] = None,
        ref_code: Optional[np.ndarray] = None,
        ref_spk_embedding: Optional[np.ndarray] = None,
        x_vector_only_mode: bool = False,
        non_streaming_mode: bool = False,
    ) -> PromptInputs:
        return self.prompt_builder.build(
            text=text,
            language=language,
            ref_text=ref_text,
            ref_code=ref_code,
            ref_spk_embedding=ref_spk_embedding,
            x_vector_only_mode=x_vector_only_mode,
            non_streaming_mode=non_streaming_mode,
        )

    def clone_prefill(
        self,
        text: str,
        language: str = "auto",
        ref_text: Optional[str] = None,
        ref_code: Optional[np.ndarray] = None,
        ref_spk_embedding: Optional[np.ndarray] = None,
        x_vector_only_mode: bool = False,
        non_streaming_mode: bool = False,
    ) -> TalkerPrefillOutputs:
        prompt = self.build_clone_prompt(
            text=text,
            language=language,
            ref_text=ref_text,
            ref_code=ref_code,
            ref_spk_embedding=ref_spk_embedding,
            x_vector_only_mode=x_vector_only_mode,
            non_streaming_mode=non_streaming_mode,
        )
        return self.run_prefill(prompt)

    def clone_prefill_from_prompt_item(
        self,
        text: str,
        prompt_item: VoiceClonePromptItem,
        language: str = "auto",
        non_streaming_mode: bool = False,
    ) -> TalkerPrefillOutputs:
        prompt = self.prompt_builder.build_from_prompt_item(
            text=text,
            prompt_item=prompt_item,
            language=language,
            non_streaming_mode=non_streaming_mode,
        )
        return self.run_prefill(prompt)

    def clone_prefill_from_reference(
        self,
        text: str,
        ref_audio: str | Path | tuple[np.ndarray, int],
        ref_text: Optional[str],
        language: str = "auto",
        x_vector_only_mode: bool = False,
        non_streaming_mode: bool = False,
    ) -> TalkerPrefillOutputs:
        prompt = self.prompt_builder.build_from_reference(
            text=text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            language=language,
            x_vector_only_mode=x_vector_only_mode,
            non_streaming_mode=non_streaming_mode,
        )
        return self.run_prefill(prompt)

    def generate_clone_audio_from_reference(
        self,
        text: str,
        ref_audio: str | Path | tuple[np.ndarray, int],
        ref_text: Optional[str],
        language: str = "auto",
        x_vector_only_mode: bool = False,
        non_streaming_mode: bool = False,
        max_new_tokens: int = 2048,
        do_sample: bool | None = True,
        top_k: int | None = 50,
        top_p: float | None = 1.0,
        temperature: float | None = 0.9,
        repetition_penalty: float | None = 1.05,
        min_new_tokens: int = 2,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = 1234,
        return_timings: bool = False,
    ) -> AudioGenerationOutputs:
        timing = GenerationTimer() if return_timings else None
        start = time.perf_counter()
        prompt = self.prompt_builder.build_from_reference(
            text=text,
            ref_audio=ref_audio,
            ref_text=ref_text,
            language=language,
            x_vector_only_mode=x_vector_only_mode,
            non_streaming_mode=non_streaming_mode,
        )
        if timing is not None:
            timing.add("build_prompt", time.perf_counter() - start)
        result = self.generate_audio_from_prompt(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            rng=rng,
            seed=seed,
            timing=timing,
        )
        if timing is not None:
            result.metadata["timings"] = timing.summary()
        return result

    @staticmethod
    def _resolve_stream_context_mode(context_mode: str | None, x_vector_only_mode: bool) -> str:
        if context_mode is None:
            return "speaker_embedding" if x_vector_only_mode else "ref_code_icl"

        mode = str(context_mode or "speaker_embedding").lower()
        if mode in {"speaker", "speaker_embedding", "xvector", "x_vector"}:
            return "speaker_embedding"
        if mode in {"icl", "ref_code_icl", "in_context", "non_streaming_icl"}:
            return "ref_code_icl"
        raise ValueError("context_mode must be 'speaker_embedding' or 'ref_code_icl'")

    def prepare_clone_reference(
        self,
        ref_audio: str | Path | tuple[np.ndarray, int],
        ref_text: Optional[str],
    ) -> VoiceCloneReference:
        prompt_builder = self.prompt_builder
        audio_key = prompt_builder._reference_audio_cache_key(ref_audio)
        audio, sr = prompt_builder._load_reference_audio_cached(ref_audio, audio_key)
        ref_code = prompt_builder._encode_reference_audio_cached(audio_key, audio, sr)
        speaker_embedding = prompt_builder._encode_speaker_embedding_cached(audio_key, audio, sr)
        return VoiceCloneReference(
            ref_text=ref_text or "",
            ref_code=np.ascontiguousarray(ref_code),
            speaker_embedding=np.ascontiguousarray(speaker_embedding),
            metadata={"audio_key": audio_key},
        )

    def create_clone_stream_from_reference(
        self,
        ref_audio: str | Path | tuple[np.ndarray, int],
        ref_text: Optional[str],
        language: str = "auto",
        x_vector_only_mode: bool = True,
        context_mode: str | None = None,
        max_new_tokens: int = DEFAULT_STREAM_MAX_NEW_TOKENS,
        do_sample: bool | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
        min_new_tokens: int = DEFAULT_STREAM_MIN_NEW_TOKENS,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = DEFAULT_STREAM_SEED,
        audio_chunk_frames: int = DEFAULT_STREAM_AUDIO_CHUNK_FRAMES,
        left_context_frames: int = DEFAULT_STREAM_LEFT_CONTEXT_FRAMES,
        min_text_chunk_chars: int = DEFAULT_MIN_TEXT_CHUNK_CHARS,
        max_text_chunk_chars: int = DEFAULT_MAX_TEXT_CHUNK_CHARS,
        segment_granularity: str = "default",
        debug_stream: bool = DEFAULT_STREAM_DEBUG,
        debug_stream_summary: bool = False,
        debug_stream_every_n: int = 5,
        anchor_text: str = DEFAULT_STREAM_ANCHOR_TEXT,
        anchor_seed: int | None = DEFAULT_STREAM_SEED,
        cache_anchor: bool = True,
        max_history_code_frames: int = DEFAULT_STREAM_HISTORY_CODE_FRAMES,
        prepared_reference: VoiceCloneReference | None = None,
    ) -> VoiceCloneEmbeddingSegmentStreamingSession | VoiceCloneIclSegmentStreamingSession:
        # 两种 Base clone 模式都会先生成一份不输出音频的固定 anchor；之后每个
        # 正文 segment 重新 prefill 固定 anchor 和阈值内的滚动正文历史：
        # - speaker_embedding：用说话人向量生成固定 anchor；
        # - ref_code_icl：用参考 text+codec 生成固定 anchor，再永久与参考条件一起复用。
        resolved_mode = self._resolve_stream_context_mode(context_mode, x_vector_only_mode)
        if resolved_mode == "ref_code_icl":
            return VoiceCloneIclSegmentStreamingSession(
                model=self,
                ref_audio=ref_audio,
                ref_text=ref_text,
                language=language,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                min_new_tokens=min_new_tokens,
                eos_token_id=eos_token_id,
                rng=rng,
                seed=seed,
                audio_chunk_frames=audio_chunk_frames,
                left_context_frames=left_context_frames,
                min_text_chunk_chars=min_text_chunk_chars,
                max_text_chunk_chars=max_text_chunk_chars,
                segment_granularity=segment_granularity,
                debug_stream=debug_stream,
                debug_stream_summary=debug_stream_summary,
                debug_stream_every_n=debug_stream_every_n,
                anchor_text=anchor_text,
                anchor_seed=anchor_seed,
                cache_anchor=cache_anchor,
                max_history_code_frames=max_history_code_frames,
                prepared_reference=prepared_reference,
            )
        return VoiceCloneEmbeddingSegmentStreamingSession(
            model=self,
            ref_audio=ref_audio,
            ref_text=ref_text,
            language=language,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            rng=rng,
            seed=seed,
            audio_chunk_frames=audio_chunk_frames,
            left_context_frames=left_context_frames,
            min_text_chunk_chars=min_text_chunk_chars,
            max_text_chunk_chars=max_text_chunk_chars,
            segment_granularity=segment_granularity,
            debug_stream=debug_stream,
            debug_stream_summary=debug_stream_summary,
            debug_stream_every_n=debug_stream_every_n,
            anchor_text=anchor_text,
            anchor_seed=anchor_seed,
            cache_anchor=cache_anchor,
            max_history_code_frames=max_history_code_frames,
            prepared_reference=prepared_reference,
        )

    def stream_clone_audio_from_reference(
        self,
        text_deltas,
        ref_audio: str | Path | tuple[np.ndarray, int],
        ref_text: Optional[str],
        language: str = "auto",
        x_vector_only_mode: bool = False,
        context_mode: str | None = "ref_code_icl",
        max_new_tokens: int = DEFAULT_STREAM_MAX_NEW_TOKENS,
        do_sample: bool | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        temperature: float | None = None,
        repetition_penalty: float | None = None,
        min_new_tokens: int = DEFAULT_STREAM_MIN_NEW_TOKENS,
        eos_token_id: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = DEFAULT_STREAM_SEED,
        audio_chunk_frames: int = DEFAULT_STREAM_AUDIO_CHUNK_FRAMES,
        left_context_frames: int = DEFAULT_STREAM_LEFT_CONTEXT_FRAMES,
        min_text_chunk_chars: int = DEFAULT_MIN_TEXT_CHUNK_CHARS,
        max_text_chunk_chars: int = DEFAULT_MAX_TEXT_CHUNK_CHARS,
        segment_granularity: str = "default",
        debug_stream: bool = DEFAULT_STREAM_DEBUG,
        debug_stream_summary: bool = False,
        debug_stream_every_n: int = 5,
        anchor_text: str = DEFAULT_STREAM_ANCHOR_TEXT,
        anchor_seed: int | None = DEFAULT_STREAM_SEED,
        cache_anchor: bool = True,
        max_history_code_frames: int = DEFAULT_STREAM_HISTORY_CODE_FRAMES,
        prepared_reference: VoiceCloneReference | None = None,
    ):
        # 对外最常用的 Base clone 流式入口。text_deltas 可以是字符串，也可以是
        # 逐段文本的可迭代对象；函数本身是 generator，会持续 yield AudioGenerationOutputs。
        session = self.create_clone_stream_from_reference(
            ref_audio=ref_audio,
            ref_text=ref_text,
            language=language,
            x_vector_only_mode=x_vector_only_mode,
            context_mode=context_mode,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            min_new_tokens=min_new_tokens,
            eos_token_id=eos_token_id,
            rng=rng,
            seed=seed,
            audio_chunk_frames=audio_chunk_frames,
            left_context_frames=left_context_frames,
            min_text_chunk_chars=min_text_chunk_chars,
            max_text_chunk_chars=max_text_chunk_chars,
            segment_granularity=segment_granularity,
            debug_stream=debug_stream,
            debug_stream_summary=debug_stream_summary,
            debug_stream_every_n=debug_stream_every_n,
            anchor_text=anchor_text,
            anchor_seed=anchor_seed,
            cache_anchor=cache_anchor,
            max_history_code_frames=max_history_code_frames,
            prepared_reference=prepared_reference,
        )
        yield from self._iter_text_delta_stream(session, text_deltas)
