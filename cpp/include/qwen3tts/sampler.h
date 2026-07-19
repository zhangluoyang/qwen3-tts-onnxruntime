#pragma once

#include <cstdint>
#include <vector>

namespace qwen3tts {

struct SamplingOptions {
  bool do_sample = false;
  int top_k = 50;
  float top_p = 1.0f;
  float temperature = 0.9f;
  float repetition_penalty = 1.0f;
  int64_t eos_token_id = 2150;
  int64_t vocab_size = 3072;
  int64_t first_codebook_mask_tail = 1024;
  int64_t min_new_tokens = 0;
  uint64_t seed = 1234;
};

// 与 numpy.random.default_rng(seed) 使用相同的 SeedSequence + PCG64。
// 这样相同 seed、logits 和采样参数在 Python/C++ 中产生相同随机数流。
class Pcg64 {
 public:
  explicit Pcg64(uint64_t seed);
  uint64_t NextUInt64();
  double RandomDouble();

 private:
  using UInt128 = unsigned __int128;
  UInt128 state_ = 0;
  UInt128 increment_ = 1;
};

class MainTokenSampler {
 public:
  explicit MainTokenSampler(SamplingOptions options);
  MainTokenSampler(SamplingOptions options, Pcg64* rng);

  int64_t Sample(const std::vector<float>& logits,
                 const std::vector<int64_t>& generated_first_tokens,
                 bool suppress_eos = false);

 private:
  void ApplyMasks(std::vector<float>& scores,
                  const std::vector<int64_t>& generated_first_tokens,
                  bool suppress_eos) const;
  int64_t Greedy(const std::vector<float>& scores) const;
  int64_t SampleTopKTopP(const std::vector<float>& scores);

  SamplingOptions options_;
  Pcg64 owned_rng_;
  Pcg64* rng_;
};

}  // namespace qwen3tts
