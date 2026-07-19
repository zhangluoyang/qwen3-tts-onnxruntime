#include "qwen3tts/clone_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace qwen3tts {
namespace {

using Clock = std::chrono::steady_clock;

double SecondsSince(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

std::vector<int64_t> Range(int64_t begin, int64_t end) {
  std::vector<int64_t> out(static_cast<size_t>(std::max<int64_t>(0, end - begin)));
  for (size_t i = 0; i < out.size(); ++i) out[i] = begin + static_cast<int64_t>(i);
  return out;
}

void ValidateRank3(const FloatTensor& tensor, const std::string& name) {
  if (tensor.shape().size() != 3 || tensor.shape()[0] != 1) {
    throw std::invalid_argument(name + " must have shape [1,T,H]");
  }
}

FloatTensor BuildExactTalkerAttentionMask(const Int64Tensor& attention_mask,
                                          const std::vector<int64_t>& cache_position) {
  const auto& shape = attention_mask.shape();
  if (shape.size() != 2) {
    throw std::invalid_argument("attention_mask must have shape [B,K]");
  }
  const int64_t batch = shape[0];
  const int64_t key_len = shape[1];
  const int64_t query_len = static_cast<int64_t>(cache_position.size());
  constexpr float kFloat16Min = -65504.0f;
  FloatTensor exact({batch, 1, query_len, key_len},
                    std::vector<float>(static_cast<size_t>(batch * query_len * key_len), kFloat16Min));
  for (int64_t b = 0; b < batch; ++b) {
    for (int64_t q = 0; q < query_len; ++q) {
      const bool query_valid = query_len != key_len || attention_mask.values()[static_cast<size_t>(b * key_len + q)] != 0;
      if (!query_valid) continue;
      for (int64_t k = 0; k < key_len; ++k) {
        const bool key_valid = attention_mask.values()[static_cast<size_t>(b * key_len + k)] != 0;
        if (!key_valid || k > cache_position[static_cast<size_t>(q)]) continue;
        const size_t index = static_cast<size_t>(((b * query_len + q) * key_len) + k);
        exact.values()[index] = 0.0f;
      }
    }
  }
  return exact;
}

float RoundFloat16(float value) {
  return Ort::Float16_t(value).ToFloat();
}

struct TokenizerDecodeAuxInputs {
  FloatTensor attention_mask;
  FloatTensor rope_cos;
  FloatTensor rope_sin;
};

TokenizerDecodeAuxInputs BuildTokenizerDecodeAuxInputs(int64_t codes_length) {
  if (codes_length <= 0) throw std::invalid_argument("codes_length must be positive");
  constexpr int64_t kSlidingWindow = 72;
  constexpr int64_t kHeadDim = 64;
  constexpr float kRopeTheta = 10000.0f;
  constexpr float kFloat16Min = -65504.0f;

  FloatTensor attention_mask(
      {1, 1, codes_length, codes_length},
      std::vector<float>(static_cast<size_t>(codes_length * codes_length), kFloat16Min));
  for (int64_t query = 0; query < codes_length; ++query) {
    const int64_t first_key = std::max<int64_t>(0, query - kSlidingWindow + 1);
    for (int64_t key = first_key; key <= query; ++key) {
      attention_mask.values()[static_cast<size_t>(query * codes_length + key)] = 0.0f;
    }
  }

  std::vector<float> inv_freq(static_cast<size_t>(kHeadDim / 2));
  for (int64_t i = 0; i < kHeadDim / 2; ++i) {
    const float frequency_index = static_cast<float>(i * 2);
    const float value = 1.0f / std::pow(kRopeTheta, frequency_index / static_cast<float>(kHeadDim));
    inv_freq[static_cast<size_t>(i)] = RoundFloat16(value);
  }

  FloatTensor rope_cos({1, codes_length, kHeadDim});
  FloatTensor rope_sin({1, codes_length, kHeadDim});
  for (int64_t position = 0; position < codes_length; ++position) {
    const float position_value = RoundFloat16(static_cast<float>(position));
    for (int64_t i = 0; i < kHeadDim / 2; ++i) {
      const float frequency = RoundFloat16(position_value * inv_freq[static_cast<size_t>(i)]);
      const float cos_value = std::cos(frequency);
      const float sin_value = std::sin(frequency);
      for (int64_t half = 0; half < 2; ++half) {
        const int64_t dim = i + half * (kHeadDim / 2);
        const size_t index = static_cast<size_t>(position * kHeadDim + dim);
        rope_cos.values()[index] = cos_value;
        rope_sin.values()[index] = sin_value;
      }
    }
  }
  return {std::move(attention_mask), std::move(rope_cos), std::move(rope_sin)};
}

}  // namespace

ClonePipeline::ClonePipeline(CloneRuntimeConfig config)
    : config_(std::move(config)),
      env_(ORT_LOGGING_LEVEL_WARNING, "qwen3tts_cpp"),
      talker_core_(env_, OrtRunnerOptions{config_.onnx_dir / "talker" / "talker_core.onnx",
                                          config_.use_cuda, config_.cuda_device_id}),
      sub_talker_sample_(env_, OrtRunnerOptions{config_.onnx_dir / "decode" / "sub_talker_sample.onnx",
                                                config_.use_cuda, config_.cuda_device_id}),
      tokenizer_decode_(env_, OrtRunnerOptions{config_.onnx_dir / "tokenizer" / "tokenizer12hz_decode_chunk.onnx",
                                               config_.use_cuda, config_.cuda_device_id}) {}

std::vector<std::pair<std::string, double>> ClonePipeline::SessionLoadTimings() const {
  return {
      {"talker_core", talker_core_.LoadSeconds()},
      {"sub_talker_sample", sub_talker_sample_.LoadSeconds()},
      {"tokenizer_decode", tokenizer_decode_.LoadSeconds()},
  };
}

CloneResult ClonePipeline::Run(const CloneInputs& inputs) {
  return Run(inputs, nullptr);
}

CloneResult ClonePipeline::Run(const CloneInputs& inputs, Pcg64* rng) {
  ValidateRank3(inputs.inputs_embeds, "inputs_embeds");
  ValidateRank3(inputs.trailing_text_hidden, "trailing_text_hidden");
  ValidateRank3(inputs.tts_pad_embed, "tts_pad_embed");

  SamplingOptions sampling;
  sampling.do_sample = config_.do_sample;
  sampling.top_k = config_.top_k;
  sampling.top_p = config_.top_p;
  sampling.temperature = config_.temperature;
  sampling.repetition_penalty = config_.repetition_penalty;
  sampling.eos_token_id = config_.eos_token_id;
  sampling.vocab_size = config_.vocab_size;
  sampling.first_codebook_mask_tail = config_.first_codebook_mask_tail;
  sampling.min_new_tokens = config_.min_new_tokens;
  sampling.seed = config_.seed;
  Pcg64 owned_rng(config_.seed);
  Pcg64* active_rng = rng == nullptr ? &owned_rng : rng;
  MainTokenSampler sampler(sampling, active_rng);

  auto prefill_start = Clock::now();
  auto state = RunPrefill(inputs);
  auto prefill_end = Clock::now();
  const int64_t max_codec_frames = std::max<int64_t>(config_.max_new_tokens - 1, 1);
  std::vector<int64_t> generated_first_tokens;
  std::vector<int64_t> frames;
  frames.reserve(static_cast<size_t>(max_codec_frames * config_.num_code_groups));

  CloneResult result;
  double main_token_sample_seconds = 0.0;
  double frame_decode_seconds = 0.0;
  double sub_talker_sample_seconds = 0.0;
  double talker_core_decode_seconds = 0.0;
  auto decode_loop_start = Clock::now();
  for (int64_t step = 0; step < max_codec_frames; ++step) {
    auto sample_start = Clock::now();
    int64_t first_token = sampler.Sample(state.logits, generated_first_tokens);
    main_token_sample_seconds += SecondsSince(sample_start, Clock::now());
    if (first_token == config_.eos_token_id) {
      result.stopped = true;
      result.stop_reason = "eos";
      break;
    }

    FloatTensor text_embed = TextEmbedForStep(inputs, step);
    auto frame_start = Clock::now();
    auto decoded = RunDecodeStep(std::move(state), first_token, text_embed, active_rng);
    frame_decode_seconds += SecondsSince(frame_start, Clock::now());
    sub_talker_sample_seconds += decoded.sub_talker_sample_seconds;
    talker_core_decode_seconds += decoded.talker_core_decode_seconds;
    state = std::move(decoded.state);
    generated_first_tokens.push_back(first_token);
    const auto& row = decoded.codebook_tokens.values();
    if (static_cast<int64_t>(row.size()) != config_.num_code_groups) {
      throw std::runtime_error("sub_talker_sample returned unexpected codebook token count");
    }
    frames.insert(frames.end(), row.begin(), row.end());
  }
  auto decode_loop_end = Clock::now();

  result.generated_codes = MakeGeneratedCodes(frames);
  Int64Tensor full_codes = ConcatCodesBatch1(inputs.ref_code, result.generated_codes);
  auto audio_start = Clock::now();
  result.audio = DecodeAudio(full_codes, inputs.ref_code.shape()[1]);
  auto audio_end = Clock::now();
  result.sample_rate = config_.audio_sample_rate;
  result.timings = {
      {"prefill", SecondsSince(prefill_start, prefill_end)},
      {"decode_loop", SecondsSince(decode_loop_start, decode_loop_end)},
      {"main_token_sample", main_token_sample_seconds},
      {"frame_decode", frame_decode_seconds},
      {"sub_talker_sample", sub_talker_sample_seconds},
      {"talker_core_decode", talker_core_decode_seconds},
      {"audio_decode", SecondsSince(audio_start, audio_end)},
  };
  return result;
}

CloneResult ClonePipeline::Run(const CloneInputs& inputs, const CloneRuntimeConfig& runtime_config) {
  return Run(inputs, runtime_config, nullptr);
}

CloneResult ClonePipeline::Run(const CloneInputs& inputs,
                               const CloneRuntimeConfig& runtime_config,
                               Pcg64* rng) {
  CloneRuntimeConfig previous = config_;
  config_ = runtime_config;
  try {
    CloneResult result = Run(inputs, rng);
    config_ = previous;
    return result;
  } catch (...) {
    config_ = previous;
    throw;
  }
}

ClonePipeline::TalkerState ClonePipeline::RunPrefill(const CloneInputs& inputs) {
  const int64_t seq_len = inputs.inputs_embeds.shape()[1];
  std::unordered_map<std::string, Ort::Value> feed;
  feed.emplace("inputs_embeds", talker_core_.MakeFloatInput(inputs.inputs_embeds, "inputs_embeds"));
  auto cache_position = Range(0, seq_len);
  const auto exact_attention_mask = BuildExactTalkerAttentionMask(inputs.attention_mask, cache_position);
  feed.emplace("attention_mask", talker_core_.MakeFloatInput(exact_attention_mask, "attention_mask"));
  feed.emplace("cache_position", talker_core_.MakeInt64Input({seq_len}, cache_position));

  for (int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    FloatTensor empty_kv({1, config_.num_key_value_heads, 0, config_.head_dim});
    feed.emplace("past_key_" + std::to_string(layer), talker_core_.MakeFloatInput(empty_kv, "past_key_" + std::to_string(layer)));
    feed.emplace("past_value_" + std::to_string(layer), talker_core_.MakeFloatInput(empty_kv, "past_value_" + std::to_string(layer)));
  }

  auto outputs = talker_core_.RunIo(feed, TalkerOutputNames(), TalkerDeviceOutputs());
  TalkerState state;
  state.logits = talker_core_.CopyLastLogits(outputs[0]);
  state.last_hidden = std::move(outputs[1]);
  state.past_keys.reserve(static_cast<size_t>(config_.num_hidden_layers));
  state.past_values.reserve(static_cast<size_t>(config_.num_hidden_layers));
  for (int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    state.past_keys.push_back(std::move(outputs[2 + static_cast<size_t>(layer) * 2]));
    state.past_values.push_back(std::move(outputs[3 + static_cast<size_t>(layer) * 2]));
  }
  state.past_len = seq_len;
  return state;
}

ClonePipeline::DecodeStepOutput ClonePipeline::RunDecodeStep(TalkerState state,
                                                             int64_t first_token,
                                                             const FloatTensor& text_embed,
                                                             Pcg64* rng) {
  if (rng == nullptr) throw std::invalid_argument("residual sampling requires a PCG64 state");
  std::unordered_map<std::string, Ort::Value> sample_feed;
  std::vector<int64_t> first_token_values{first_token};
  std::vector<float> residual_random_values(static_cast<size_t>(config_.num_code_groups - 1));
  for (float& value : residual_random_values) value = static_cast<float>(rng->RandomDouble());
  const FloatTensor residual_random(
      {1, config_.num_code_groups - 1},
      std::move(residual_random_values));
  sample_feed.emplace("first_token", sub_talker_sample_.MakeInt64Input({1}, first_token_values));
  sample_feed.emplace("last_hidden", std::move(state.last_hidden));
  sample_feed.emplace("text_embed", sub_talker_sample_.MakeFloatInput(text_embed, "text_embed"));
  sample_feed.emplace(
      "residual_random_u",
      sub_talker_sample_.MakeFloatInput(residual_random, "residual_random_u"));
  auto sample_start = Clock::now();
  auto sample_outputs = sub_talker_sample_.RunIoBinding(sample_feed, {"codebook_tokens", "decode_embed"});
  auto sample_end = Clock::now();
  Int64Tensor codebook_tokens = sub_talker_sample_.CopyInt64Tensor(sample_outputs[0]);

  std::unordered_map<std::string, Ort::Value> core_feed;
  core_feed.emplace("inputs_embeds", std::move(sample_outputs[1]));
  std::vector<int64_t> attention_values(static_cast<size_t>(state.past_len + 1), 1);
  std::vector<int64_t> cache_pos{state.past_len};
  const Int64Tensor attention_mask({1, state.past_len + 1}, std::move(attention_values));
  const auto exact_attention_mask = BuildExactTalkerAttentionMask(attention_mask, cache_pos);
  core_feed.emplace("attention_mask", talker_core_.MakeFloatInput(exact_attention_mask, "attention_mask"));
  core_feed.emplace("cache_position", talker_core_.MakeInt64Input({1}, cache_pos));
  for (int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    core_feed.emplace("past_key_" + std::to_string(layer), std::move(state.past_keys[static_cast<size_t>(layer)]));
    core_feed.emplace("past_value_" + std::to_string(layer), std::move(state.past_values[static_cast<size_t>(layer)]));
  }

  auto core_start = Clock::now();
  auto core_outputs = talker_core_.RunIoBinding(core_feed, TalkerOutputNames());
  auto core_end = Clock::now();
  TalkerState next;
  next.logits = talker_core_.CopyLastLogits(core_outputs[0]);
  next.last_hidden = std::move(core_outputs[1]);
  next.past_keys.reserve(static_cast<size_t>(config_.num_hidden_layers));
  next.past_values.reserve(static_cast<size_t>(config_.num_hidden_layers));
  for (int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    next.past_keys.push_back(std::move(core_outputs[2 + static_cast<size_t>(layer) * 2]));
    next.past_values.push_back(std::move(core_outputs[3 + static_cast<size_t>(layer) * 2]));
  }
  next.past_len = state.past_len + 1;
  return DecodeStepOutput{std::move(next), std::move(codebook_tokens),
                          SecondsSince(sample_start, sample_end), SecondsSince(core_start, core_end)};
}

FloatTensor ClonePipeline::TextEmbedForStep(const CloneInputs& inputs, int64_t step) const {
  if (step < inputs.trailing_text_hidden.shape()[1]) return SliceAxis1(inputs.trailing_text_hidden, step, step + 1);
  return inputs.tts_pad_embed;
}

FloatTensor ClonePipeline::DecodeAudio(const Int64Tensor& full_codes, int64_t context_frames) const {
  std::vector<float> chunks;
  const int64_t total_frames = full_codes.shape()[1];
  int64_t start_frame = context_frames;
  while (start_frame < total_frames) {
    int64_t end_frame = std::min(start_frame + config_.tokenizer_decode_chunk_frames, total_frames);
    int64_t left_context = std::min(config_.tokenizer_decode_context_frames, start_frame);
    int64_t input_start = start_frame - left_context;
    Int64Tensor code_chunk = SliceCodes(full_codes, input_start, end_frame);

    FloatTensor audio_values = DecodeAudioChunk(code_chunk, left_context);

    int64_t expected = (end_frame - start_frame) * config_.decode_upsample_rate;
    if (static_cast<int64_t>(audio_values.size()) < expected) {
      throw std::runtime_error("tokenizer decode returned fewer samples than expected");
    }
    const int64_t valid_end = static_cast<int64_t>(audio_values.size());
    chunks.insert(chunks.end(),
                  audio_values.values().begin() + static_cast<std::ptrdiff_t>(valid_end - expected),
                  audio_values.values().begin() + static_cast<std::ptrdiff_t>(valid_end));
    start_frame = end_frame;
  }
  const int64_t sample_count = static_cast<int64_t>(chunks.size());
  return FloatTensor({sample_count}, std::move(chunks));
}

FloatTensor ClonePipeline::DecodeAudioChunk(const Int64Tensor& code_chunk, int64_t context_frames) const {
  std::unordered_map<std::string, Ort::Value> feed;
  feed.emplace("audio_codes", tokenizer_decode_.MakeInt64Input(code_chunk));
  std::vector<int64_t> context_value{context_frames};
  feed.emplace("context_frames", tokenizer_decode_.MakeInt64Input({}, context_value));
  const auto aux = BuildTokenizerDecodeAuxInputs(code_chunk.shape()[1]);
  feed.emplace("attention_mask", tokenizer_decode_.MakeFloatInput(aux.attention_mask, "attention_mask"));
  feed.emplace("rope_cos", tokenizer_decode_.MakeFloatInput(aux.rope_cos, "rope_cos"));
  feed.emplace("rope_sin", tokenizer_decode_.MakeFloatInput(aux.rope_sin, "rope_sin"));
  auto outputs = tokenizer_decode_.RunIo(feed, {"audio_values", "lengths"}, {});
  FloatTensor audio_values = tokenizer_decode_.CopyFloatTensor(outputs[0]);
  Int64Tensor lengths = tokenizer_decode_.CopyInt64Tensor(outputs[1]);

  int64_t reported = lengths.empty() ? static_cast<int64_t>(audio_values.size()) : lengths.values()[0];
  if (reported > static_cast<int64_t>(audio_values.size())) {
    throw std::runtime_error("tokenizer decode output is shorter than its reported length");
  }
  if (reported < static_cast<int64_t>(audio_values.size())) {
    audio_values.values().resize(static_cast<size_t>(reported));
    audio_values.shape() = {reported};
  }
  return audio_values;
}

std::vector<std::string> ClonePipeline::TalkerOutputNames() const {
  std::vector<std::string> names{"logits", "last_hidden"};
  for (int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    names.push_back("new_past_key_" + std::to_string(layer));
    names.push_back("new_past_value_" + std::to_string(layer));
  }
  return names;
}

std::unordered_set<std::string> ClonePipeline::TalkerDeviceOutputs() const {
  std::unordered_set<std::string> names{"last_hidden"};
  for (int64_t layer = 0; layer < config_.num_hidden_layers; ++layer) {
    names.insert("new_past_key_" + std::to_string(layer));
    names.insert("new_past_value_" + std::to_string(layer));
  }
  return names;
}

Int64Tensor ClonePipeline::MakeGeneratedCodes(const std::vector<int64_t>& frames) const {
  if (frames.empty()) return Int64Tensor({1, 0, config_.num_code_groups});
  if (frames.size() % static_cast<size_t>(config_.num_code_groups) != 0) {
    throw std::invalid_argument("generated frame/codebook count mismatch");
  }
  return Int64Tensor({1, static_cast<int64_t>(frames.size() / static_cast<size_t>(config_.num_code_groups)),
                      config_.num_code_groups},
                     frames);
}

}  // namespace qwen3tts
