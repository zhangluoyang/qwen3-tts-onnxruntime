from __future__ import annotations

import os
from pathlib import Path
import time
import numpy as np
import soundfile as sf

os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

from src.design_model import DesignQwen3TTSOnnxModel


MODEL_DIR_CANDIDATES = [
    Path("/home/zhang/.cache/modelscope/hub/models/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"),
    Path("/home/zhang/.cache/modelscope/hub/models/Qwen/Qwen3-TTS-12Hz-1___7B-VoiceDesign"),
]
ONNX_DIR = "onnx_design_fp16"
OUTPUT_DIR = Path("outputs")

LANGUAGE = "chinese"
INSTRUCT = "年轻女性，声音温柔清澈，语速适中，情绪坚定。"
STREAM_TEXT_DELTAS = [
    "小医仙身着淡紫色长裙,",
    "纤细腰肢束着一条银丝软带,",
    "一头乌黑长发如瀑般垂至腰际,",
    "几缕碎发轻掩着那张清丽中略带苍白的俏脸；",
    "她眉如远山含黛，",
    "眸若秋水映月，",
    "唇边总挂着一丝若有若无的浅笑，",
    "仿佛能化解世间所有伤痛——然而那笑意深处却藏着一抹令人心疼的孤寂，",
    "那是厄难毒体与生俱来的诅咒，",
    "是她以毕生之力抗争的宿命；",
    "玉手纤纤，",
    "指尖时常萦绕着淡淡的七彩毒雾，",
    "却偏偏能用这些夺人性命的毒物炼就救死扶伤的灵药，",
    "一如她矛盾而动人的存在：",
    "既是令人闻风丧胆的毒女，",
    "又是那个在青山镇小医馆里温柔为穷苦百姓诊治的善良姑娘，",
    "待到后来与萧炎并肩而行，",
    "那双素来沉静的眸子终于多了几分生机与暖意，",
    "宛如被春风拂过的寒潭，",
    "泛起粼粼波光。"
]

STREAM_TEXT = "".join(STREAM_TEXT_DELTAS)
DEBUG_STREAM = os.environ.get("QWEN3TTS_DEBUG_STREAM", "0").strip().lower() in {"1", "true", "yes", "on"}
STREAM_LOG = os.environ.get("QWEN3TTS_STREAM_LOG", "0").strip().lower() in {"1", "true", "yes", "on"}
SAVE_STREAM_CHUNKS = os.environ.get("QWEN3TTS_SAVE_STREAM_CHUNKS", "0").strip().lower() in {"1", "true", "yes", "on"}
KV_ANCHOR_SEGMENT_COUNT = 3
PINNED_ANCHOR_SEGMENT_COUNT = 1
MIN_TEXT_CHUNK_CHARS = 16
MAX_TEXT_CHUNK_CHARS = 64
AUDIO_CHUNK_FRAMES = int(os.environ.get("QWEN3TTS_AUDIO_CHUNK_FRAMES", "24"))
TEXT_DELTA_INTERVAL_SECONDS = float(os.environ.get("QWEN3TTS_TEXT_DELTA_INTERVAL_SECONDS", "0.05"))


def resolve_model_dir() -> str:
    for path in MODEL_DIR_CANDIDATES:
        if path.exists():
            return str(path)
    candidates = ", ".join(str(path) for path in MODEL_DIR_CANDIDATES)
    raise FileNotFoundError(f"VoiceDesign model directory not found. Tried: {candidates}")


def save_audio(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    sf.write(path, audio, int(sample_rate))
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    mean_abs = float(np.mean(np.abs(audio))) if audio.size else 0.0
    print(f"saved={path} samples={audio.size} peak={peak:.6f} mean_abs={mean_abs:.6f}")


def run_realtime_stream(
    session,
    text_deltas,
    output_path: Path,
    chunk_dir: Path | None = None,
    request_started_at: float | None = None,
    stream_log: bool = False,
) -> None:
    """模拟实时文本源，并在每个音频 chunk 产生时立刻写出。"""
    request_started_at = time.perf_counter() if request_started_at is None else request_started_at
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if chunk_dir is not None:
        chunk_dir.mkdir(parents=True, exist_ok=True)
        for stale_chunk in chunk_dir.glob("chunk_*.wav"):
            stale_chunk.unlink()
    writer = None
    sample_rate = None
    chunk_index = 0
    total_samples = 0
    first_audio_at = None
    previous_audio_at = None

    def consume_audio(chunks) -> None:
        nonlocal writer, sample_rate, chunk_index, total_samples, first_audio_at, previous_audio_at
        for chunk in chunks:
            if not chunk.audio.size:
                continue
            now = time.perf_counter()
            audio = np.asarray(chunk.audio, dtype=np.float32).reshape(-1)
            chunk_sample_rate = int(chunk.sample_rate)
            if writer is None:
                sample_rate = chunk_sample_rate
                writer = sf.SoundFile(
                    str(output_path), mode="w", samplerate=sample_rate, channels=1, subtype="PCM_16"
                )
            elif chunk_sample_rate != sample_rate:
                raise RuntimeError(f"stream sample rate changed: {sample_rate} -> {chunk_sample_rate}")
            writer.write(audio)
            writer.flush()
            total_samples += int(audio.size)
            if first_audio_at is None:
                first_audio_at = now
            gap = 0.0 if previous_audio_at is None else now - previous_audio_at
            previous_audio_at = now
            if chunk_dir is not None:
                sf.write(chunk_dir / f"chunk_{chunk_index:02d}.wav", audio, sample_rate)
            if stream_log:
                print(
                    f"[audio] chunk={chunk_index:02d} samples={audio.size} "
                    f"audio_seconds={audio.size / sample_rate:.3f} "
                    f"ready_at={now - request_started_at:.3f}s gap={gap:.3f}s",
                    flush=True,
                )
            chunk_index += 1

    try:
        for delta_index, delta in enumerate(text_deltas):
            if delta_index and TEXT_DELTA_INTERVAL_SECONDS > 0:
                time.sleep(TEXT_DELTA_INTERVAL_SECONDS)
            if stream_log:
                print(f"[text] delta={delta_index:02d} arrived={delta!r}", flush=True)
            consume_audio(session.push_text_iter(delta))
        if stream_log:
            print("[text] end", flush=True)
        consume_audio(session.end_text_iter())
    finally:
        if writer is not None:
            writer.close()

    if first_audio_at is None or sample_rate is None:
        raise RuntimeError("stream ended without producing audio")
    elapsed = time.perf_counter() - request_started_at
    print(
        f"saved={output_path} chunks={chunk_index} samples={total_samples} "
        f"audio_seconds={total_samples / sample_rate:.3f} "
        f"ttfa={first_audio_at - request_started_at:.3f}s elapsed={elapsed:.3f}s",
        flush=True,
    )


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = DesignQwen3TTSOnnxModel(
        model_path=resolve_model_dir(),
        onnx_dir=ONNX_DIR,
        dtype=np.float16,
    )
    nonstream = model.generate_voice_design(
        text=STREAM_TEXT,
        instruct=INSTRUCT,
        language=LANGUAGE
    )
    save_audio(OUTPUT_DIR / "voice_design_nonstream.wav", nonstream.audio, nonstream.sample_rate)
    start = time.perf_counter()
    session = model.create_voice_design_stream(
        instruct=INSTRUCT,
        language=LANGUAGE,
        max_kv_cache_len=256,
        kv_anchor_segment_count=KV_ANCHOR_SEGMENT_COUNT,
        pinned_anchor_segment_count=PINNED_ANCHOR_SEGMENT_COUNT,
        min_text_chunk_chars=MIN_TEXT_CHUNK_CHARS,
        max_text_chunk_chars=MAX_TEXT_CHUNK_CHARS,
        audio_chunk_frames=AUDIO_CHUNK_FRAMES,
        seed=1234,
        debug_stream=DEBUG_STREAM,
    )
    chunk_dir = OUTPUT_DIR / "voice_design_stream_chunks" if SAVE_STREAM_CHUNKS else None
    run_realtime_stream(
        session,
        STREAM_TEXT_DELTAS,
        OUTPUT_DIR / "voice_design_stream.wav",
        chunk_dir=chunk_dir,
        request_started_at=start,
        stream_log=STREAM_LOG,
    )

if __name__ == "__main__":
    main()
