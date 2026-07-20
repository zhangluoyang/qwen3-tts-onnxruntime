#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "qwen3tts/qwen_model.h"
#include "qwen3tts/wav_writer.h"

namespace {

bool EnvFlag(const char* name, bool default_value) {
  const char* raw = std::getenv(name);
  if (!raw) return default_value;
  std::string value(raw);
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  return value == "1" || value == "true" || value == "yes" || value == "on";
}

std::string EnvValue(const char* name, const std::string& default_value) {
  const char* raw = std::getenv(name);
  return raw ? std::string(raw) : default_value;
}

int64_t EnvInt64(const char* name, int64_t default_value) {
  const char* raw = std::getenv(name);
  if (!raw) return default_value;
  size_t parsed = 0;
  const std::string value(raw);
  const int64_t result = std::stoll(value, &parsed);
  if (parsed != value.size()) throw std::invalid_argument(std::string(name) + " must be an integer");
  return result;
}

double EnvDouble(const char* name, double default_value) {
  const char* raw = std::getenv(name);
  if (!raw) return default_value;
  size_t parsed = 0;
  const std::string value(raw);
  const double result = std::stod(value, &parsed);
  if (parsed != value.size()) throw std::invalid_argument(std::string(name) + " must be a number");
  return result;
}

const char* kBaseModelDir = "/home/zhang/.cache/modelscope/hub/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base";
const char* kCustomModelDir = "/home/zhang/.cache/modelscope/hub/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice";

std::vector<std::filesystem::path> DesignModelCandidates() {
  return {
      "/home/zhang/.cache/modelscope/hub/models/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
      "/home/zhang/.cache/modelscope/hub/models/Qwen/Qwen3-TTS-12Hz-1___7B-VoiceDesign",
  };
}

std::filesystem::path ResolveDesignModelDir() {
  for (const auto& path : DesignModelCandidates()) {
    if (std::filesystem::exists(path)) return path;
  }
  throw std::runtime_error("VoiceDesign model dir not found in default local model directories");
}

std::string NonstreamText() {
  return "小医仙身着淡紫色长裙，纤细腰肢束着一条银丝软带，一头乌黑长发如瀑般垂至腰际，几缕碎发轻掩着那张清丽中略带苍白的俏脸；她眉如远山含黛，眸若秋水映月，唇边总挂着一丝若有若无的浅笑，仿佛能化解世间所有伤痛——然而那笑意深处却藏着一抹令人心疼的孤寂，那是厄难毒体与生俱来的诅咒，是她以毕生之力抗争的宿命；玉手纤纤，指尖时常萦绕着淡淡的七彩毒雾，却偏偏能用这些夺人性命的毒物炼就救死扶伤的灵药，一如她矛盾而动人的存在：既是令人闻风丧胆的毒女，又是那个在青山镇小医馆里温柔为穷苦百姓诊治的善良姑娘，待到后来与萧炎并肩而行，那双素来沉静的眸子终于多了几分生机与暖意，宛如被春风拂过的寒潭，泛起粼粼波光。";
}

std::vector<std::string> StreamDeltas() {
  return {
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
      "泛起粼粼波光。",
  };
}

std::string JoinText(const std::vector<std::string>& parts) {
  std::string out;
  for (const auto& item : parts) out += item;
  return out;
}

qwen3tts::TextDeltaSource MakeTextDeltaSource(const std::vector<std::string>& deltas) {
  return [&deltas, delta_index = size_t{0}]() mutable -> std::optional<std::string> {
    if (delta_index >= deltas.size()) return std::nullopt;
    return deltas[delta_index++];
  };
}

void PrintAudioStats(const std::string& label, const std::vector<float>& audio) {
  float peak = 0.0f;
  double sum_abs = 0.0;
  for (float v : audio) {
    peak = std::max(peak, std::abs(v));
    sum_abs += std::abs(v);
  }
  const double mean_abs = audio.empty() ? 0.0 : sum_abs / static_cast<double>(audio.size());
  std::cout << label << ".audio_samples=" << audio.size() << "\n";
  std::cout << label << ".audio_peak_abs=" << peak << "\n";
  std::cout << label << ".audio_mean_abs=" << mean_abs << "\n";
}

void SaveResult(const std::filesystem::path& path, const qwen3tts::CloneResult& result) {
  std::filesystem::create_directories(path.parent_path());
  qwen3tts::WriteWavMono16(path, result.audio.values(), result.sample_rate);
  std::cout << "saved=" << path.string() << "\n";
  std::cout << "generated_frames=" << result.generated_codes.shape()[1] << "\n";
  std::cout << "stopped=" << (result.stopped ? "true" : "false") << "\n";
  std::cout << "stop_reason=" << result.stop_reason << "\n";
  PrintAudioStats(path.stem().string(), result.audio.values());
}

class RealtimeStreamSink {
 public:
  using Clock = std::chrono::steady_clock;

  RealtimeStreamSink(std::filesystem::path output_path,
                     int sample_rate,
                     bool save_stream_chunks,
                     bool stream_log,
                     double text_delta_interval_seconds)
      : output_path_(std::move(output_path)),
        chunk_dir_(output_path_.parent_path() / (output_path_.stem().string() + "_chunks")),
        sample_rate_(sample_rate),
        save_stream_chunks_(save_stream_chunks),
        stream_log_(stream_log),
        text_delta_interval_seconds_(text_delta_interval_seconds),
        started_at_(Clock::now()),
        writer_(output_path_, sample_rate_) {
    if (text_delta_interval_seconds_ < 0.0) {
      throw std::invalid_argument("QWEN3TTS_TEXT_DELTA_INTERVAL_SECONDS must be non-negative");
    }
    if (save_stream_chunks_) {
      std::filesystem::create_directories(chunk_dir_);
      for (const auto& entry : std::filesystem::directory_iterator(chunk_dir_)) {
        const auto filename = entry.path().filename().string();
        if (entry.is_regular_file() && filename.rfind("chunk_", 0) == 0 && entry.path().extension() == ".wav") {
          std::filesystem::remove(entry.path());
        }
      }
    }
  }

  void OnTextDelta(size_t delta_index, const std::string& delta) {
    if (delta_index > 0 && text_delta_interval_seconds_ > 0.0) {
      std::this_thread::sleep_for(std::chrono::duration<double>(text_delta_interval_seconds_));
    }
    if (stream_log_) {
      std::cout << "[text] delta=" << std::setw(2) << std::setfill('0') << delta_index
                << std::setfill(' ') << " arrived=" << std::quoted(delta) << "\n" << std::flush;
    }
  }

  void OnAudioChunk(const qwen3tts::CloneResult& chunk) {
    if (chunk.audio.empty()) return;
    if (chunk.sample_rate != sample_rate_) {
      throw std::runtime_error("stream sample rate changed: " + std::to_string(sample_rate_) +
                               " -> " + std::to_string(chunk.sample_rate));
    }

    const auto ready_at = Clock::now();
    if (!has_first_audio_) {
      first_audio_at_ = ready_at;
      has_first_audio_ = true;
    }
    const double gap = has_previous_audio_
                           ? std::chrono::duration<double>(ready_at - previous_audio_at_).count()
                           : 0.0;
    previous_audio_at_ = ready_at;
    has_previous_audio_ = true;

    writer_.Append(chunk.audio.values());
    writer_.Flush();
    for (float value : chunk.audio.values()) {
      peak_ = std::max(peak_, std::abs(value));
      sum_abs_ += std::abs(value);
    }
    total_samples_ += chunk.audio.size();

    if (save_stream_chunks_) {
      std::ostringstream filename;
      filename << "chunk_" << std::setw(2) << std::setfill('0') << chunk_count_ << ".wav";
      const auto chunk_path = chunk_dir_ / filename.str();
      qwen3tts::WriteWavMono16(chunk_path, chunk.audio.values(), chunk.sample_rate);
      if (stream_log_) {
        std::cout << "saved_chunk=" << chunk_path.string() << " samples=" << chunk.audio.size() << "\n";
      }
    }

    if (stream_log_) {
      std::ostringstream line;
      line << std::fixed << std::setprecision(3)
           << "[audio] chunk=" << std::setw(2) << std::setfill('0') << chunk_count_
           << std::setfill(' ') << " samples=" << chunk.audio.size()
           << " audio_seconds=" << static_cast<double>(chunk.audio.size()) / sample_rate_
           << " ready_at=" << std::chrono::duration<double>(ready_at - started_at_).count() << "s"
           << " gap=" << gap << "s";
      std::cout << line.str() << "\n" << std::flush;
    }
    ++chunk_count_;
  }

  void Finish() {
    writer_.Flush();
    if (!has_first_audio_) throw std::runtime_error("stream ended without producing audio");
    const auto finished_at = Clock::now();
    const double mean_abs = total_samples_ == 0 ? 0.0 : sum_abs_ / static_cast<double>(total_samples_);
    std::ostringstream line;
    line << std::fixed << std::setprecision(3)
         << "saved=" << output_path_.string()
         << " chunks=" << chunk_count_
         << " samples=" << total_samples_
         << " audio_seconds=" << static_cast<double>(total_samples_) / sample_rate_
         << " ttfa=" << std::chrono::duration<double>(first_audio_at_ - started_at_).count() << "s"
         << " elapsed=" << std::chrono::duration<double>(finished_at - started_at_).count() << "s"
         << " peak=" << peak_
         << " mean_abs=" << mean_abs;
    std::cout << line.str() << "\n" << std::flush;
  }

 private:
  std::filesystem::path output_path_;
  std::filesystem::path chunk_dir_;
  int sample_rate_ = 24000;
  bool save_stream_chunks_ = false;
  bool stream_log_ = false;
  double text_delta_interval_seconds_ = 0.0;
  Clock::time_point started_at_;
  Clock::time_point first_audio_at_;
  Clock::time_point previous_audio_at_;
  bool has_first_audio_ = false;
  bool has_previous_audio_ = false;
  qwen3tts::WavMono16StreamWriter writer_;
  size_t chunk_count_ = 0;
  uint64_t total_samples_ = 0;
  float peak_ = 0.0f;
  double sum_abs_ = 0.0;
};

}  // namespace

int main() {
  try {
    // 这个示例程序不需要命令行参数，所有路径和文本都在这里固定好。
    // 默认从仓库根目录运行，直接执行 ./cpp/build/qwen3tts_examples 即可。
    const std::filesystem::path base_model_dir = kBaseModelDir;
    const std::filesystem::path custom_model_dir = kCustomModelDir;
    const std::filesystem::path design_model_dir = ResolveDesignModelDir();
    const std::filesystem::path base_onnx_dir = "onnx_fp16";
    const std::filesystem::path custom_onnx_dir = "onnx_custom_fp16";
    const std::filesystem::path design_onnx_dir = "onnx_design_fp16";
    const std::filesystem::path output_dir = "outputs/cpp_examples";

    // Base Clone 参考音频和参考文本，与 Python 样例保持一致。
    const qwen3tts::VoiceCloneReference reference{"data/ref_from_mp3_24k_mono.wav", "告诉自己，不要怕"};

    // CustomVoice / VoiceDesign 条件，与 Python 样例保持一致。
    const std::string speaker = "serena";
    const std::string language = "chinese";
    const std::string custom_instruct = "语气温柔自然，情绪平稳，典型的御姐甜美风";
    const std::string design_instruct = "年轻女性，声音温柔清澈，语速适中，情绪坚定。";

    // 默认使用 CUDA 和 Python 样例一致的采样参数。
    const bool use_cuda = true;
    const bool debug_stream = EnvFlag("QWEN3TTS_DEBUG_STREAM", false);
    const bool stream_log = EnvFlag("QWEN3TTS_STREAM_LOG", false);
    const bool save_stream_chunks = EnvFlag("QWEN3TTS_SAVE_STREAM_CHUNKS", false);
    const bool skip_nonstream = EnvFlag("QWEN3TTS_SKIP_NONSTREAM", false);
    const int64_t audio_chunk_frames = EnvInt64("QWEN3TTS_AUDIO_CHUNK_FRAMES", 24);
    const double text_delta_interval_seconds =
        EnvDouble("QWEN3TTS_TEXT_DELTA_INTERVAL_SECONDS", 0.05);
    if (audio_chunk_frames <= 0) {
      throw std::invalid_argument("QWEN3TTS_AUDIO_CHUNK_FRAMES must be positive");
    }
    const std::string example_model = EnvValue("QWEN3TTS_EXAMPLE_MODEL", "all");
    const std::string base_stream_context_mode =
        EnvValue("QWEN3TTS_BASE_STREAM_CONTEXT_MODE", "icl");
    if (base_stream_context_mode != "embedding" && base_stream_context_mode != "icl") {
      throw std::invalid_argument("QWEN3TTS_BASE_STREAM_CONTEXT_MODE must be embedding/icl");
    }
    if (example_model != "all" && example_model != "base" &&
        example_model != "custom" && example_model != "design") {
      throw std::invalid_argument("QWEN3TTS_EXAMPLE_MODEL must be all/base/custom/design");
    }
    qwen3tts::GenerationOptions generation;
    // 与 scripts/_single_paragraph_stream_test.py 的 STREAM_OPTIONS 一致。
    generation.repetition_penalty = 1.0f;

    const auto deltas = StreamDeltas();
    const auto nonstream_text = NonstreamText();
    const auto design_nonstream_text = JoinText(deltas);
    auto configure_realtime_callbacks = [&](qwen3tts::SegmentStreamOptions& options,
                                            RealtimeStreamSink& sink) {
      auto* sink_ptr = &sink;
      options.audio_chunk_frames = audio_chunk_frames;
      options.collect_output_chunks = false;
      options.text_delta_callback =
          [sink_ptr](size_t delta_index, const std::string& delta) {
            sink_ptr->OnTextDelta(delta_index, delta);
          };
      options.text_end_callback = [stream_log]() {
        if (stream_log) std::cout << "[text] end\n" << std::flush;
      };
      options.audio_chunk_callback =
          [sink_ptr](const qwen3tts::CloneResult& chunk) { sink_ptr->OnAudioChunk(chunk); };
    };

    // Base 模型单独放在一个作用域里：跑完两个 Base 样例后立即析构，
    // 释放 ONNX Runtime session 和 CUDA 显存，再加载下一个模型。
    if (example_model == "all" || example_model == "base") {
      qwen3tts::BaseQwen3TTSOnnxModel base({base_model_dir, base_onnx_dir, use_cuda});

      // 1. Base Clone 非流式。
      if (!skip_nonstream) {
        auto result = base.GenerateCloneAudioFromReference(nonstream_text, reference, language, false, false, generation);
        SaveResult(output_dir / "base_clone_nonstream.wav", result);
      }

      // 2. Base Clone 流式：embedding / ICL 都按 Python 当前实现逐段构建
      // 完整 prompt，每段独立 prefill，段内按 codec frame 持续返回音频。
      {
        const auto stream_path = output_dir / ("base_clone_stream_" + base_stream_context_mode + ".wav");
        RealtimeStreamSink sink(stream_path,
                                static_cast<int>(base.AudioSampleRate()),
                                save_stream_chunks,
                                stream_log,
                                text_delta_interval_seconds);
        qwen3tts::SegmentStreamOptions stream_options;
        stream_options.generation = generation;
        stream_options.context_mode = base_stream_context_mode == "icl"
                                          ? qwen3tts::StreamContextMode::kRefCodeIcl
                                          : qwen3tts::StreamContextMode::kSpeakerEmbedding;
        stream_options.max_kv_cache_len = 256;
        stream_options.kv_anchor_segment_count = 4;
        stream_options.pinned_anchor_segment_count = 1;
        stream_options.max_anchor_code_frames = 360;
        stream_options.debug_stream = debug_stream;
        configure_realtime_callbacks(stream_options, sink);
        auto text_source = MakeTextDeltaSource(deltas);
        base.StreamCloneAudioFromReference(text_source, reference, language, stream_options);
        sink.Finish();
      }
    }

    // CustomVoice 模型单独作用域，避免和 Base / VoiceDesign 同时占用显存。
    if (example_model == "all" || example_model == "custom") {
      qwen3tts::CustomQwen3TTSOnnxModel custom({custom_model_dir, custom_onnx_dir, use_cuda});

      // 3. CustomVoice 非流式。
      if (!skip_nonstream) {
        auto result = custom.GenerateCustomVoice(nonstream_text, speaker, language, custom_instruct, generation);
        SaveResult(output_dir / "custom_voice_nonstream.wav", result);
      }

      // 4. CustomVoice 流式：与 Python 一致，每个完整文本段独立 prefill，
      // 仅把生成到 EOS 的 text+codec 保存为下一段 anchor。
      {
        RealtimeStreamSink sink(output_dir / "custom_voice_stream.wav",
                                static_cast<int>(custom.AudioSampleRate()),
                                save_stream_chunks,
                                stream_log,
                                text_delta_interval_seconds);
        qwen3tts::SegmentStreamOptions stream_options;
        stream_options.generation = generation;
        stream_options.max_kv_cache_len = 256;
        stream_options.kv_anchor_segment_count = 4;
        stream_options.pinned_anchor_segment_count = 1;
        stream_options.max_anchor_code_frames = 360;
        stream_options.debug_stream = debug_stream;
        configure_realtime_callbacks(stream_options, sink);
        auto text_source = MakeTextDeltaSource(deltas);
        custom.StreamCustomVoice(text_source, speaker, language, custom_instruct, stream_options);
        sink.Finish();
      }
    }

    // VoiceDesign 模型最后加载，前两类模型已经离开作用域并释放资源。
    if (example_model == "all" || example_model == "design") {
      qwen3tts::DesignQwen3TTSOnnxModel design({design_model_dir, design_onnx_dir, use_cuda});

      // 5. VoiceDesign 非流式。
      if (!skip_nonstream) {
        auto result = design.GenerateVoiceDesign(design_nonstream_text, design_instruct, language, generation);
        SaveResult(output_dir / "voice_design_nonstream.wav", result);
      }

      // 6. VoiceDesign 流式：与 Python 一致，每个完整文本段独立 prefill，
      // 保留首段 pinned anchor 和最近完成的 rolling anchors。
      {
        RealtimeStreamSink sink(output_dir / "voice_design_stream.wav",
                                static_cast<int>(design.AudioSampleRate()),
                                save_stream_chunks,
                                stream_log,
                                text_delta_interval_seconds);
        qwen3tts::SegmentStreamOptions stream_options;
        stream_options.generation = generation;
        stream_options.max_kv_cache_len = 256;
        stream_options.kv_anchor_segment_count = 4;
        stream_options.pinned_anchor_segment_count = 1;
        stream_options.max_anchor_code_frames = 360;
        stream_options.debug_stream = debug_stream;
        configure_realtime_callbacks(stream_options, sink);
        auto text_source = MakeTextDeltaSource(deltas);
        design.StreamVoiceDesign(text_source, design_instruct, language, stream_options);
        sink.Finish();
      }
    }

    return 0;
  } catch (const std::exception& exc) {
    std::cerr << "error: " << exc.what() << "\n";
    return 1;
  }
}
