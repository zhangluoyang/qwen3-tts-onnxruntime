# Qwen3-TTS ONNX Runtime

Qwen3-TTS 的 ONNX Runtime 推理与导出实现，支持 Base、CustomVoice、VoiceDesign，以及 Python/C++ 流式生成。

项目介绍：[Qwen3-TTS ONNX Runtime 实践](https://zhuanlan.zhihu.com/p/2049974407729243443)

## 安装

```bash
pip install -r requirements.txt
```

## 导出 ONNX

以 Base 模型为例：

```bash
python export_onnx.py \
  --model-path /home/zhang/.cache/modelscope/hub/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --output-dir onnx_fp16 \
  --dtype fp16 \
  --device cuda \
  --components all \
  --verify
```

另外两种模型只需替换路径和输出目录：

| 模型 | 模型目录后缀 | ONNX 目录 |
|---|---|---|
| Base | `1.7B-Base` | `onnx_fp16` |
| CustomVoice | `1.7B-CustomVoice` | `onnx_custom_fp16` |
| VoiceDesign | `1.7B-VoiceDesign` | `onnx_design_fp16` |

主 talker 和 sub-talker residual 采样均默认开启；residual 随机数作为 ONNX 显式输入，保证 Python/C++ 同 seed 可复现。

## Python 测试

```bash
# Base：默认 embedding，也可指定 --context-mode icl
python test_base_clone_stream_and_nonstream.py --context-mode icl --skip-nonstream

python test_custom_voice_stream_and_nonstream.py --skip-nonstream
python test_voice_design_stream_and_nonstream.py --skip-nonstream
```

仅测试流式时增加 `--skip-nonstream`。音频写入 `outputs/`。

流式日志和分段 WAV 默认都关闭。Python 和 C++ 使用相同的环境变量，需要时临时开启：

```bash
QWEN3TTS_DEBUG_STREAM=1 \
QWEN3TTS_STREAM_LOG=1 \
QWEN3TTS_SAVE_STREAM_CHUNKS=1 \
python test_base_clone_stream_and_nonstream.py --skip-nonstream
```

- `QWEN3TTS_DEBUG_STREAM=1`：输出内部流式调试信息。
- `QWEN3TTS_STREAM_LOG=1`：输出每段文本和每个音频块的进度。
- `QWEN3TTS_SAVE_STREAM_CHUNKS=1`：额外保存每个音频块；最终汇总 WAV 无论是否开启都会保存。

## C++

```bash
bash cpp/scripts/download_deps.sh
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
```

常用 Base ICL 流式测试：

```bash
QWEN3TTS_EXAMPLE_MODEL=base \
QWEN3TTS_BASE_STREAM_CONTEXT_MODE=icl \
QWEN3TTS_SKIP_NONSTREAM=1 \
QWEN3TTS_AUDIO_CHUNK_FRAMES=24 \
./cpp/build/qwen3tts_examples
```

主要参数：

| 参数 | 可选值/含义 |
|---|---|
| `QWEN3TTS_EXAMPLE_MODEL` | `all/base/custom/design` |
| `QWEN3TTS_BASE_STREAM_CONTEXT_MODE` | `embedding/icl` |
| `QWEN3TTS_SKIP_NONSTREAM` | `1` 表示只跑流式 |
| `QWEN3TTS_AUDIO_CHUNK_FRAMES` | 每个音频块的 codec 帧数，默认 `24` |
| `QWEN3TTS_DEBUG_STREAM` | 内部调试日志，默认 `0` |
| `QWEN3TTS_STREAM_LOG` | 逐块文本/音频日志，默认 `0` |
| `QWEN3TTS_SAVE_STREAM_CHUNKS` | 保存每个流式 WAV，默认 `0` |

C++ 音频写入 `outputs/cpp_examples/`；Base 最终文件为 `base_clone_stream_embedding.wav` 或 `base_clone_stream_icl.wav`。
