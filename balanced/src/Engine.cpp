#include "Engine.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace balanced {
namespace {
float clean(float value) noexcept {
  return std::isfinite(value) ? value : 0.0f;
}
}  // namespace

void Engine::prepare(std::unique_ptr<Kernel> next, Mode mode) {
  kernel_ = std::move(next);
  mode_ = mode;
  // Offline rendering may be split anywhere. The first result can be read
  // on collecting sample 127. Live playback has the whole block on entry.
  delay_ = mode == Mode::render ? 2 * kAlign : kAlign;
  release_ = static_cast<float>(std::exp(std::log(.001) / (.1 * kRate)));
  reset();
}

void Engine::dropHistory() noexcept {
  if (kernel_ && dirty_)
    kernel_->reset();
  dirty_ = false;
  collected_ = 0;
  emitted_ = kHop;
  skip_ = kAlign;
  fade_ = 0;
}

void Engine::reset() noexcept {
  dropHistory();
  dry_ = {};
  cursor_ = 0;
  envelope_ = 0;
  hold_ = 0;
}

bool Engine::advance() noexcept {
  collected_ = 0;
  dirty_ = true;
  if (!kernel_->run(input_.data(), output_.data())) {
    dropHistory();
    return false;
  }
  emitted_ = 0;
  return true;
}

// Same linked confidence envelope as StemgenRT's OutputWriter.
float Engine::confidence(float peak) noexcept {
  if (peak >= envelope_) {
    envelope_ = peak;
    hold_ = kRate / 20;
  } else if (hold_ > 0) {
    --hold_;
  } else {
    envelope_ = release_ * envelope_ + (1.0f - release_) * peak;
  }
  constexpr float low = 0.0000158489f, high = 0.000251189f;
  const float t =
      std::clamp((envelope_ - low) * (1.0f / (high - low)), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

void Engine::write(const Buses& buses,
                   int index,
                   float left,
                   float right,
                   int offset) noexcept {
  const auto slot = static_cast<std::size_t>(cursor_);
  const float dry[2]{dry_[0][slot], dry_[1][slot]};
  dry_[0][slot] = clean(left);
  dry_[1][slot] = clean(right);
  if (++cursor_ == delay_)
    cursor_ = 0;

  bool valid = offset >= 0 && skip_ == 0;
  if (offset >= 0 && skip_ > 0)
    --skip_;
  fade_ = valid ? std::min(1.f, fade_ + 1.f / 64) : 0.f;
  const float gain =
      fade_ * confidence(std::max(std::abs(dry[0]), std::abs(dry[1])));
  for (std::size_t ch = 0; ch < 2; ++ch) {
    std::array<float, 5> sample{dry[ch], 0, 0, dry[ch], 0};
    if (valid) {
      const auto i = ch * kHop + static_cast<std::size_t>(offset);
      const float drums = output_[i] * gain;
      const float bass = output_[2 * kHop + i] * gain;
      const float vocals = output_[4 * kHop + i] * gain;
      const float other = dry[ch] - drums - bass - vocals;
      if (std::isfinite(other))
        sample = {dry[ch], drums, bass, other, vocals};
    }
    for (std::size_t bus = 0; bus < sample.size(); ++bus)
      if (float* out = buses[bus][ch])
        out[index] = sample[bus];
  }
}

bool Engine::process(const Buses& buses, int frames, bool bypass) noexcept {
  if (frames <= 0)
    return true;
  const float* left = buses[0][0];
  const float* right = buses[0][1];
  bool usable =
      !bypass && kernel_ &&
      (mode_ == Mode::render || (mode_ == Mode::live && frames == kHop));
  if (usable && mode_ == Mode::live) {
    for (int i = 0; i < kHop; ++i) {
      if (!std::isfinite(left[i]) || !std::isfinite(right[i])) {
        usable = false;
        break;
      }
      input_[i] = left[i];
      input_[kHop + i] = right[i];
    }
    if (usable)
      usable = advance();
  }
  if (!usable)
    dropHistory();
  bool ok = usable;
  for (int i = 0; i < frames; ++i) {
    const float l = left[i], r = right[i];
    if (usable && mode_ == Mode::render) {
      if (!std::isfinite(l) || !std::isfinite(r)) {
        dropHistory();
        ok = false;
      } else {
        input_[collected_] = l;
        input_[kHop + collected_] = r;
        if (++collected_ == kHop && !advance())
          ok = false;
      }
    }
    const int offset = emitted_ < kHop ? emitted_++ : -1;
    write(buses, i, l, r, offset);
  }
  return ok || bypass;
}
}  // namespace balanced
