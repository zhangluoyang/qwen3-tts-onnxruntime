#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <vector>

namespace qwen3tts {

void WriteWavMono16(const std::filesystem::path& path, const std::vector<float>& audio, int sample_rate);

class WavMono16StreamWriter {
 public:
  WavMono16StreamWriter(const std::filesystem::path& path, int sample_rate);
  ~WavMono16StreamWriter();

  WavMono16StreamWriter(const WavMono16StreamWriter&) = delete;
  WavMono16StreamWriter& operator=(const WavMono16StreamWriter&) = delete;

  void Append(const std::vector<float>& audio);
  void Flush();
  uint64_t SamplesWritten() const { return samples_written_; }

 private:
  void UpdateHeader();

  std::filesystem::path path_;
  std::ofstream out_;
  int sample_rate_ = 0;
  uint64_t samples_written_ = 0;
};

}
