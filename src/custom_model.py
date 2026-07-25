from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from src.builders import CustomVoicePromptBuilder, PromptInputs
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


class CustomVoiceSegmentStreamingSession(FixedAnchorSegmentStreamingSession):
    """CustomVoice 固定 voice anchor 加滚动正文历史的分段流式会话。"""

    stream_debug_prefix = "custom_segment"
    init_debug_prefix = "custom_session"
    stream_debug_mode = "custom_voice_fixed_anchor_rolling_history_segment_prompt"

    def __init__(
        self,
        model: "CustomQwen3TTSOnnxModel",
        language: str = "auto",
        speaker: str = "",
        instruct: str | None = None,
        **kwargs,
    ) -> None:
        self.speaker = str(speaker or "").strip().lower()
        self.instruct = instruct
        super().__init__(model=model, language=language, **kwargs)

    def _init_debug_extra(self) -> dict[str, Any]:
        return {
            "speaker": self.speaker,
            "instruct": self.instruct or "",
        }

    def _build_segment_prompt(
        self,
        segment: str,
        anchor_text: str,
        anchor_code: np.ndarray | None,
    ) -> PromptInputs:
        return self.model.prompt_builder.build(
            text=segment,
            speaker=self.speaker,
            language=self.language,
            instruct=self.instruct,
            non_streaming_mode=True,
            anchor_text=anchor_text,
            anchor_code=anchor_code,
        )


class CustomQwen3TTSOnnxModel(Qwen3TTSOnnxModelBase):
    prompt_builder_cls = CustomVoicePromptBuilder

    def supported_speakers(self) -> list[str]:
        return self.prompt_builder.supported_speakers()

    def build_prompt(
        self,
        text: str,
        speaker: str,
        language: str = "auto",
        instruct: Optional[str] = None,
        non_streaming_mode: bool = True,
    ) -> PromptInputs:
        return self.prompt_builder.build(
            text=text,
            speaker=speaker,
            language=language,
            instruct=instruct,
            non_streaming_mode=non_streaming_mode,
        )

    def prefill(self, *args, **kwargs) -> TalkerPrefillOutputs:
        return self.run_prefill(self.build_prompt(*args, **kwargs))

    def generate_custom_voice(
        self,
        text: str,
        speaker: str,
        language: str = "auto",
        instruct: Optional[str] = None,
        non_streaming_mode: bool = False,
        max_new_tokens: int = 1024,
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
            speaker=speaker,
            language=language,
            instruct=instruct,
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

    def iter_custom_audio_chunks(self, text: str, speaker: str, language: str = "auto", instruct: Optional[str] = None, **kwargs):
        prompt = self.build_prompt(text=text, speaker=speaker, language=language, instruct=instruct, non_streaming_mode=True)
        yield from self.iter_audio_chunks_from_prompt(prompt=prompt, **kwargs)

    def create_custom_voice_stream(
        self,
        speaker: str,
        language: str = "auto",
        instruct: Optional[str] = None,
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
    ) -> CustomVoiceSegmentStreamingSession:
        # 固定 anchor 永久保留；已完成正文在阈值内作为短期 text+codec 历史复用。
        return CustomVoiceSegmentStreamingSession(
            model=self,
            speaker=speaker,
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

    def stream_custom_voice(
        self,
        text_deltas,
        speaker: str,
        language: str = "auto",
        instruct: Optional[str] = None,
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
        # 便捷 generator：把 text_deltas 逐段推入 session，并在末尾自动 end_text。
        # 返回的每个 chunk 都是 AudioGenerationOutputs，chunk.audio 是本次新增 PCM。
        session = self.create_custom_voice_stream(
            speaker=speaker,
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
        yield from self._iter_text_delta_stream(session, text_deltas)
