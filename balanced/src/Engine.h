#pragma once

#include <array>
#include <cstddef>
#include <istream>
#include <memory>

namespace balanced {
inline constexpr int kHop = 128;
inline constexpr int kRate = 44100;
inline constexpr int kAlign = kHop - 1;
inline constexpr int kLiveSamples = kHop + kAlign;
static_assert(kLiveSamples * 10000 <= 58 * kRate);

// Construct and destroy only when playback is stopped. Each call advances one
// complete stereo hop. The caller owns all audio and must keep buffers
// distinct.
class Kernel {
public:
  virtual ~Kernel() = default;
  virtual void reset() noexcept = 0;
  virtual bool run(const float* input, float* output) noexcept = 0;
};
std::unique_ptr<Kernel> makeKernel(std::istream& network, std::istream& head);

using Buses = std::array<std::array<float*, 2>, 5>;

enum class Mode { live, render, dry };

class Engine {
public:
  void prepare(std::unique_ptr<Kernel> next, Mode mode);
  void reset() noexcept;
  int latency() const noexcept { return delay_; }
  // Main contains the stereo input on entry. Disabled stem buses are null.
  // Returns false on an unexpected fallback, including a missing model.
  bool process(const Buses& buses, int frames, bool bypass) noexcept;

private:
  void dropHistory() noexcept;
  bool advance() noexcept;
  float confidence(float peak) noexcept;
  void write(const Buses& buses,
             int index,
             float left,
             float right,
             int offset) noexcept;

  std::unique_ptr<Kernel> kernel_;
  Mode mode_{Mode::dry};
  int delay_{kAlign};
  std::array<std::array<float, 2 * kAlign>, 2> dry_{};
  int cursor_{};
  std::array<float, 2 * kHop> input_{};
  std::array<float, 8 * kHop> output_{};
  int collected_{};
  int emitted_{kHop};
  int skip_{kAlign};
  bool dirty_{false};
  float fade_{};
  float envelope_{};
  int hold_{};
  float release_{};
};
}  // namespace balanced
