#include "qwen3tts/sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace qwen3tts {
namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

std::vector<float> SoftmaxSelected(const std::vector<float>& scores, const std::vector<int64_t>& indices) {
  float max_score = kNegInf;
  for (int64_t idx : indices) max_score = std::max(max_score, scores[static_cast<size_t>(idx)]);
  std::vector<float> probs(indices.size(), 0.0f);
  float total = 0.0f;
  for (size_t i = 0; i < indices.size(); ++i) {
    float score = scores[static_cast<size_t>(indices[i])];
    float v = std::isfinite(score) ? std::exp(score - max_score) : 0.0f;
    probs[i] = v;
    total += v;
  }
  if (!std::isfinite(total) || total <= 0.0) {
    std::fill(probs.begin(), probs.end(), 1.0f / static_cast<float>(std::max<size_t>(1, probs.size())));
    return probs;
  }
  for (float& p : probs) p /= total;
  return probs;
}

uint32_t HashMix(uint32_t value, uint32_t* hash_constant) {
  constexpr uint32_t kMultiplier = 0x931e8875U;
  value ^= *hash_constant;
  *hash_constant *= kMultiplier;
  value *= *hash_constant;
  value ^= value >> 16;
  return value;
}

uint32_t Mix(uint32_t left, uint32_t right) {
  uint32_t result = 0xca01f9ddU * left - 0x4973f715U * right;
  result ^= result >> 16;
  return result;
}

std::vector<uint64_t> NumPySeedSequence(uint64_t seed) {
  std::vector<uint32_t> entropy{static_cast<uint32_t>(seed)};
  if (seed >> 32) entropy.push_back(static_cast<uint32_t>(seed >> 32));

  std::vector<uint32_t> pool(4, 0);
  uint32_t hash_constant = 0x43b0d7e5U;
  for (size_t i = 0; i < pool.size(); ++i) {
    pool[i] = HashMix(i < entropy.size() ? entropy[i] : 0U, &hash_constant);
  }
  for (size_t source = 0; source < pool.size(); ++source) {
    for (size_t destination = 0; destination < pool.size(); ++destination) {
      if (source != destination) {
        pool[destination] = Mix(pool[destination], HashMix(pool[source], &hash_constant));
      }
    }
  }
  for (size_t source = pool.size(); source < entropy.size(); ++source) {
    for (size_t destination = 0; destination < pool.size(); ++destination) {
      pool[destination] = Mix(pool[destination], HashMix(entropy[source], &hash_constant));
    }
  }

  std::vector<uint32_t> state32(8);
  hash_constant = 0x8b51f9ddU;
  for (size_t i = 0; i < state32.size(); ++i) {
    uint32_t value = pool[i % pool.size()];
    value ^= hash_constant;
    hash_constant *= 0x58f38dedU;
    value *= hash_constant;
    value ^= value >> 16;
    state32[i] = value;
  }

  std::vector<uint64_t> state64(4);
  for (size_t i = 0; i < state64.size(); ++i) {
    state64[i] = static_cast<uint64_t>(state32[i * 2]) |
                 (static_cast<uint64_t>(state32[i * 2 + 1]) << 32);
  }
  return state64;
}

uint64_t RotateRight(uint64_t value, unsigned rotation) {
  return (value >> rotation) | (value << ((-rotation) & 63U));
}

}  // namespace

Pcg64::Pcg64(uint64_t seed) {
  const auto words = NumPySeedSequence(seed);
  const UInt128 initial_state = (static_cast<UInt128>(words[0]) << 64) | words[1];
  const UInt128 initial_sequence = (static_cast<UInt128>(words[2]) << 64) | words[3];
  increment_ = (initial_sequence << 1) | 1;
  NextUInt64();
  state_ += initial_state;
  NextUInt64();
}

uint64_t Pcg64::NextUInt64() {
  constexpr UInt128 kMultiplier =
      (static_cast<UInt128>(2549297995355413924ULL) << 64) | 4865540595714422341ULL;
  state_ = state_ * kMultiplier + increment_;
  const uint64_t high = static_cast<uint64_t>(state_ >> 64);
  const uint64_t low = static_cast<uint64_t>(state_);
  return RotateRight(high ^ low, static_cast<unsigned>(state_ >> 122));
}

double Pcg64::RandomDouble() {
  return static_cast<double>(NextUInt64() >> 11) * 0x1.0p-53;
}

MainTokenSampler::MainTokenSampler(SamplingOptions options)
    : options_(options), owned_rng_(options.seed), rng_(&owned_rng_) {}

MainTokenSampler::MainTokenSampler(SamplingOptions options, Pcg64* rng)
    : options_(options), owned_rng_(options.seed), rng_(rng == nullptr ? &owned_rng_ : rng) {}

int64_t MainTokenSampler::Sample(const std::vector<float>& logits,
                                 const std::vector<int64_t>& generated_first_tokens,
                                 bool suppress_eos) {
  if (logits.empty()) throw std::invalid_argument("empty logits");
  std::vector<float> scores = logits;
  ApplyMasks(scores, generated_first_tokens, suppress_eos);
  if (!options_.do_sample) return Greedy(scores);

  if (options_.temperature > 0.0f && options_.temperature != 1.0f) {
    for (float& score : scores) {
      if (std::isfinite(score)) score /= options_.temperature;
    }
  }
  return SampleTopKTopP(scores);
}

void MainTokenSampler::ApplyMasks(std::vector<float>& scores,
                                  const std::vector<int64_t>& generated_first_tokens,
                                  bool suppress_eos) const {
  if (options_.repetition_penalty != 1.0f && !generated_first_tokens.empty()) {
    std::vector<int64_t> tokens = generated_first_tokens;
    std::sort(tokens.begin(), tokens.end());
    tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    for (int64_t token : tokens) {
      if (token < 0 || token >= static_cast<int64_t>(scores.size())) continue;
      float& score = scores[static_cast<size_t>(token)];
      score = score < 0.0f ? score * options_.repetition_penalty : score / options_.repetition_penalty;
    }
  }

  int64_t start = std::max<int64_t>(0, options_.vocab_size - options_.first_codebook_mask_tail);
  int64_t end = std::min<int64_t>(options_.vocab_size, static_cast<int64_t>(scores.size()));
  for (int64_t token = start; token < end; ++token) {
    if (token != options_.eos_token_id) scores[static_cast<size_t>(token)] = kNegInf;
  }
  if ((suppress_eos || static_cast<int64_t>(generated_first_tokens.size()) < options_.min_new_tokens) &&
      options_.eos_token_id >= 0 && options_.eos_token_id < static_cast<int64_t>(scores.size())) {
    scores[static_cast<size_t>(options_.eos_token_id)] = kNegInf;
  }
}

int64_t MainTokenSampler::Greedy(const std::vector<float>& scores) const {
  return static_cast<int64_t>(std::distance(scores.begin(), std::max_element(scores.begin(), scores.end())));
}

int64_t MainTokenSampler::SampleTopKTopP(const std::vector<float>& scores) {
  std::vector<int64_t> indices(scores.size());
  std::iota(indices.begin(), indices.end(), 0);
  indices.erase(std::remove_if(indices.begin(), indices.end(), [&](int64_t idx) {
                  return !std::isfinite(scores[static_cast<size_t>(idx)]);
                }),
                indices.end());
  if (indices.empty()) return Greedy(scores);

  if (options_.top_k > 0 && options_.top_k < static_cast<int>(indices.size())) {
    size_t k = static_cast<size_t>(options_.top_k);
    std::sort(indices.begin(), indices.end(), [&](int64_t left, int64_t right) {
      const float left_score = scores[static_cast<size_t>(left)];
      const float right_score = scores[static_cast<size_t>(right)];
      return left_score == right_score ? left < right : left_score < right_score;
    });
    indices.erase(indices.begin(), indices.end() - static_cast<std::ptrdiff_t>(k));
  }

  // np.argpartition 返回的 top-k 集合内部顺序不属于公开契约。两端统一按
  // (logit, token_id) 升序排列，保证同一个 PCG64 随机数映射到同一 token。
  std::sort(indices.begin(), indices.end(), [&](int64_t left, int64_t right) {
    const float left_score = scores[static_cast<size_t>(left)];
    const float right_score = scores[static_cast<size_t>(right)];
    return left_score == right_score ? left < right : left_score < right_score;
  });

  if (options_.top_p < 1.0f && indices.size() > 1) {
    std::sort(indices.begin(), indices.end(),
              [&](int64_t left, int64_t right) {
                const float left_score = scores[static_cast<size_t>(left)];
                const float right_score = scores[static_cast<size_t>(right)];
                return left_score == right_score ? left < right : left_score > right_score;
              });
    auto probs = SoftmaxSelected(scores, indices);
    std::vector<int64_t> kept;
    float cum = 0.0f;
    for (size_t i = 0; i < indices.size(); ++i) {
      if (!kept.empty() && cum > options_.top_p) break;
      kept.push_back(indices[i]);
      cum += probs[i];
    }
    indices = std::move(kept);
  }

  if (indices.size() == 1) return indices[0];

  auto probs = SoftmaxSelected(scores, indices);
  std::vector<float> cdf(probs.size());
  std::partial_sum(probs.begin(), probs.end(), cdf.begin());
  const double sample = rng_->RandomDouble() * static_cast<double>(cdf.back());
  const auto found = std::upper_bound(cdf.begin(), cdf.end(), sample);
  const size_t position = found == cdf.end() ? cdf.size() - 1 : static_cast<size_t>(found - cdf.begin());
  return indices[position];
}

}  // namespace qwen3tts
