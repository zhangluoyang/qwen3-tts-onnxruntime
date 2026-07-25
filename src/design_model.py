from __future__ import annotations

import time
import numpy as np
from src.builders import PromptInputs, VoiceDesignPromptBuilder
from src.models import (
    AudioGenerationOutputs,
    DEFAULT_MAX_TEXT_CHUNK_CHARS,
    DEFAULT_MIN_TEXT_CHUNK_CHARS,
    DEFAULT_STREAM_AUDIO_CHUNK_FRAMES,
    DEFAULT_STREAM_ANCHOR_TEXT,
    DEFAULT_STREAM_DEBUG,
    DEFAULT_STREAM_HISTORY_CODE_FRAMES,
    DEFAULT_STREAM_LEFT_CONTEXT_FRAMES,
    DEFAULT_STREAM_MAX_NEW_TOKENS,
    DEFAULT_STREAM_MIN_NEW_TOKENS,
    DEFAULT_STREAM_SEED,
    FixedAnchorSegmentStreamingSession,
    GenerationTimer,
    Qwen3TTSOnnxModelBase,
    TalkerPrefillOutputs,
)


class VoiceDesignSegmentStreamingSession(FixedAnchorSegmentStreamingSession):
    """VoiceDesign 固定 voice anchor 加滚动正文历史的分段流式会话。"""

    stream_debug_prefix = "design_segment"
    init_debug_prefix = "design_session"
    stream_debug_mode = "voice_design_fixed_anchor_rolling_history_segment_prompt"

    def __init__(
        self,
        model: "DesignQwen3TTSOnnxModel",
        language: str = "auto",
        instruct: str | None = None,
        **kwargs,
    ) -> None:
        self.instruct = instruct
        super().__init__(model=model, language=language, **kwargs)

    def _init_debug_extra(self) -> dict[str, object]:
        return {"instruct": self.instruct or ""}

    def _build_segment_prompt(
        self,
        segment: str,
        anchor_text: str,
        anchor_code: np.ndarray | None,
    ) -> PromptInputs:
        return self.model.prompt_builder.build(
            text=segment,
            instruct=self.instruct or "",
            language=self.language,
            non_streaming_mode=True,
            anchor_text=anchor_text,
            anchor_code=anchor_code,
        )

class DesignQwen3TTSOnnxModel(Qwen3TTSOnnxModelBase):
    prompt_builder_cls = VoiceDesignPromptBuilder

    def build_prompt(
        self,
        text: str,
        instruct: str,
        language: str = "auto",
        non_streaming_mode: bool = True,
    ) -> PromptInputs:
        return self.prompt_builder.build(
            text=text,
            instruct=instruct,
            language=language,
            non_streaming_mode=non_streaming_mode,
        )

    def prefill(self, *args, **kwargs) -> TalkerPrefillOutputs:
        return self.run_prefill(self.build_prompt(*args, **kwargs))

    def generate_voice_design(
        self,
        text: str,
        instruct: str,
        language: str = "auto",
        non_streaming_mode: bool = True,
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
        prompt = self.build_prompt(
            text=text,
            instruct=instruct,
            language=language,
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

    def iter_voice_design_audio_chunks(self, text: str, instruct: str, language: str = "auto", **kwargs):
        prompt = self.build_prompt(text=text, instruct=instruct, language=language, non_streaming_mode=True)
        yield from self.iter_audio_chunks_from_prompt(prompt=prompt, **kwargs)

    def create_voice_design_stream(
        self,
        instruct: str,
        language: str = "auto",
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
        max_history_code_frames: int = DEFAULT_STREAM_HISTORY_CODE_FRAMES,
    ) -> VoiceDesignSegmentStreamingSession:
        # 固定 anchor 永久保留；已完成正文在阈值内作为短期 text+codec 历史复用。
        return VoiceDesignSegmentStreamingSession(
            model=self,
            language=language,
            instruct=instruct,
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
            max_history_code_frames=max_history_code_frames,
        )

    def stream_voice_design(
        self,
        text_deltas,
        instruct: str,
        language: str = "auto",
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
        max_history_code_frames: int = DEFAULT_STREAM_HISTORY_CODE_FRAMES,
    ):
        # 便捷 generator：自动创建 session、推入所有文本 delta，并在最后收尾 flush。
        session = self.create_voice_design_stream(
            instruct=instruct,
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
            max_history_code_frames=max_history_code_frames,
        )
        yield from self._iter_text_delta_stream(session, text_deltas)
