#include "qwen3tts/wav_writer.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace qwen3tts {
namespace {
void WriteU16(std::ofstream& out, uint16_t v) {
  out.put(static_cast<char>(v & 0xff));
  out.put(static_cast<char>((v >> 8) & 0xff));
}
void WriteU32(std::ofstream& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) out.put(static_cast<char>((v >> (8 * i)) & 0xff));
}
}  // namespace

void WriteWavMono16(const std::filesystem::path& path, const std::vector<float>& audio, int sample_rate) {
  std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("failed to write wav: " + path.string());
  const uint16_t channels = 1;
  const uint16_t bits = 16;
  const uint32_t data_bytes = static_cast<uint32_t>(audio.size() * sizeof(int16_t));
  out.write("RIFF", 4);
  WriteU32(out, 36 + data_bytes);
  out.write("WAVEfmt ", 8);
  WriteU32(out, 16);
  WriteU16(out, 1);
  WriteU16(out, channels);
  WriteU32(out, static_cast<uint32_t>(sample_rate));
  WriteU32(out, static_cast<uint32_t>(sample_rate * channels * bits / 8));
  WriteU16(out, channels * bits / 8);
  WriteU16(out, bits);
  out.write("data", 4);
  WriteU32(out, data_bytes);
  for (float x : audio) {
    x = std::max(-1.0f, std::min(1.0f, x));
    int16_t s = static_cast<int16_t>(x * 32767.0f);
    WriteU16(out, static_cast<uint16_t>(s));
  }
}

WavMono16StreamWriter::WavMono16StreamWriter(const std::filesystem::path& path, int sample_rate)
    : path_(path), sample_rate_(sample_rate) {
  if (sample_rate_ <= 0) throw std::invalid_argument("wav sample rate must be positive");
  std::filesystem::create_directories(path_.parent_path());
  out_.open(path_, std::ios::binary | std::ios::trunc);
  if (!out_) throw std::runtime_error("failed to write wav: " + path_.string());

  const uint16_t channels = 1;
  const uint16_t bits = 16;
  out_.write("RIFF", 4);
  WriteU32(out_, 36);
  out_.write("WAVEfmt ", 8);
  WriteU32(out_, 16);
  WriteU16(out_, 1);
  WriteU16(out_, channels);
  WriteU32(out_, static_cast<uint32_t>(sample_rate_));
  WriteU32(out_, static_cast<uint32_t>(sample_rate_ * channels * bits / 8));
  WriteU16(out_, channels * bits / 8);
  WriteU16(out_, bits);
  out_.write("data", 4);
  WriteU32(out_, 0);
}

WavMono16StreamWriter::~WavMono16StreamWriter() {
  try {
    Flush();
  } catch (...) {
    // 析构函数不能抛异常；显式 Flush() 仍会向调用方报告写入错误。
  }
}

void WavMono16StreamWriter::Append(const std::vector<float>& audio) {
  if (!out_) throw std::runtime_error("stream wav is not writable: " + path_.string());
  const uint64_t max_samples = std::numeric_limits<uint32_t>::max() / sizeof(int16_t);
  if (audio.size() > max_samples - samples_written_) {
    throw std::overflow_error("stream wav exceeds RIFF 32-bit data size: " + path_.string());
  }
  for (float x : audio) {
    x = std::max(-1.0f, std::min(1.0f, x));
    const int16_t sample = static_cast<int16_t>(x * 32767.0f);
    WriteU16(out_, static_cast<uint16_t>(sample));
  }
  samples_written_ += audio.size();
}

void WavMono16StreamWriter::UpdateHeader() {
  const uint32_t data_bytes = static_cast<uint32_t>(samples_written_ * sizeof(int16_t));
  out_.seekp(4, std::ios::beg);
  WriteU32(out_, 36 + data_bytes);
  out_.seekp(40, std::ios::beg);
  WriteU32(out_, data_bytes);
  out_.seekp(0, std::ios::end);
}

void WavMono16StreamWriter::Flush() {
  if (!out_.is_open()) return;
  UpdateHeader();
  out_.flush();
  if (!out_) throw std::runtime_error("failed to flush wav: " + path_.string());
}

}  // namespace qwen3tts
