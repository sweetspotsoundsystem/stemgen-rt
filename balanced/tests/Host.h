#pragma once

#include "Identity.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_cryptography/juce_cryptography.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace check {
constexpr int hop = 128, rate = 44100;
constexpr int length = 98 * hop;
using Block = juce::AudioBuffer<float>;

inline void require(bool condition, const char* problem) {
  if (!condition)
    throw std::runtime_error(problem);
}

class Reference {
public:
  explicit Reference(const juce::File& file) : data_(length * 10) {
    juce::MemoryBlock bytes;
    require(file.loadFileAsData(bytes) &&
                bytes.getSize() == data_.size() * sizeof(float) &&
                juce::SHA256(bytes).toHexString() == balanced::kFixtureHash,
            "Invalid PyTorch fixture");
    std::memcpy(data_.data(), bytes.getData(), bytes.getSize());
  }
  float sample(int ch, int t) const {
    return t < 0 || t >= length
               ? 0.f
               : data_[static_cast<std::size_t>(ch * length + t)];
  }
  float stem(int source, int ch, int t) const {
    return sample(2 + 2 * source + ch, t);
  }
  void fill(Block& b, int offset) const {
    b.clear();
    for (int ch = 0; ch < 2; ++ch)
      for (int j = 0; j < b.getNumSamples(); ++j)
        b.setSample(ch, j, sample(ch, offset + j));
  }

private:
  std::vector<float> data_;
};

class Clock final : public juce::AudioPlayHead {
public:
  juce::Optional<PositionInfo> getPosition() const override {
    PositionInfo p;
    p.setTimeInSamples(frame);
    p.setIsPlaying(playing);
    return p;
  }
  juce::int64 frame{};
  bool playing{true}, advancing{true};
};

class Host {
public:
  explicit Host(const juce::File& bundle) {
    juce::OwnedArray<juce::PluginDescription> plugins;
    format_.findAllTypesForFile(plugins, bundle.getFullPathName());
    require(plugins.size() == 1, "The bundle must expose one VST3");
    const auto& desc = *plugins[0];
    std::cout << desc.name << " " << desc.version << " | "
              << desc.manufacturerName << std::endl;
    require(desc.name == "StemgenRT" && desc.manufacturerName == "Sweet Spot" &&
                desc.version == balanced::kVersion,
            "Wrong product identity");
    juce::String error;
    instance_ = format_.createInstanceFromDescription(desc, rate, hop, error);
    if (!instance_)
      throw std::runtime_error(error.toStdString());
    instance_->setPlayHead(&clock);
    require(
        instance_->getBusCount(true) == 1 && instance_->getBusCount(false) == 5,
        "Expected one input and five output buses");
  }
  ~Host() {
    instance_->releaseResources();
    instance_->setPlayHead(nullptr);
  }
  void prepare(int size = hop,
               int hz = rate,
               bool offline = false,
               int disabled = -1) {
    auto& p = *instance_;
    p.releaseResources();
    auto layout = p.getBusesLayout();
    layout.inputBuses.getReference(0) = juce::AudioChannelSet::stereo();
    for (int i = 0; i < 5; ++i)
      layout.outputBuses.getReference(i) =
          i == disabled ? juce::AudioChannelSet::disabled()
                        : juce::AudioChannelSet::stereo();
    require(p.setBusesLayout(layout), "Rejected bus configuration");
    p.setNonRealtime(offline);
    p.prepareToPlay(hz, size);
    require(p.getTotalNumInputChannels() == 2 &&
                p.getTotalNumOutputChannels() == (disabled < 0 ? 10 : 8),
            "Wrong number of stereo channels");
    clock.frame = 0;
    clock.playing = clock.advancing = true;
    std::cout << "Prepared " << hz << " Hz, " << size << " samples, offline "
              << offline << ", PDC " << p.getLatencySamples() << std::endl;
    require(p.getLatencySamples() == (offline ? 254 : 127),
            "Incorrect host latency");
  }

  void run(Block& b, bool bypass = false) {
    midi_.clear();
    if (bypass)
      instance_->processBlockBypassed(b, midi_);
    else
      instance_->processBlock(b, midi_);
    if (clock.advancing)
      clock.frame += b.getNumSamples();
  }
  Clock clock;

private:
  juce::VST3PluginFormat format_;
  std::unique_ptr<juce::AudioPluginInstance> instance_;
  juce::MidiBuffer midi_;
};

inline void fallback(const Block& b) {
  for (int ch = 0; ch < 2; ++ch)
    for (int j = 0; j < b.getNumSamples(); ++j) {
      const auto main = b.getSample(ch, j);
      require(std::isfinite(main) && b.getSample(6 + ch, j) == main &&
                  b.getSample(2 + ch, j) == 0 && b.getSample(4 + ch, j) == 0 &&
                  b.getSample(8 + ch, j) == 0,
              "Incomplete dry fallback");
    }
}

// Independent output envelope, applied only to the reference estimates.
struct Envelope {
  float value = 0;
  int hold = 0;
  float release = static_cast<float>(std::pow(0.001, 1. / 4410.));
  float gain(float peak, int time) {
    if (peak >= value) {
      value = peak;
      hold = 2205;
    } else if (hold)
      --hold;
    else
      value = release * value + (1.f - release) * peak;
    constexpr float lo = .0000158489f, hi = .000251189f;
    const float x = std::clamp((value - lo) / (hi - lo), 0.f, 1.f);
    const float fade =
        std::clamp(static_cast<float>(time + 1) / 64.f, 0.f, 1.f);
    return fade * x * x * (3.f - 2.f * x);
  }
};

inline std::vector<float> compare(Host& app,
                                  const Reference& ref,
                                  bool offline,
                                  int disabled = -1) {
  constexpr int map[]{0, 1, 3, 2};
  const int delay = offline ? 254 : 127;
  const int channels = disabled < 0 ? 10 : 8;
  const int total = length + (offline ? 127 : 0);
  constexpr int sizes[]{1, 79, 12, 128, 257, 53, 511, 64, 130, 8};
  std::vector<float> output;
  output.reserve(static_cast<std::size_t>(total * channels));
  double peak = 0, sumPeak = 0;
  std::array<double, 4> err{}, signal{};
  Envelope env;
  int index = 0;
  for (int pos = 0; pos < total;) {
    const int n = offline ? std::min(total - pos, sizes[index++ % 10]) : hop;
    Block block(channels, n);
    ref.fill(block, pos);
    app.run(block);
    for (int i = 0; i < n; ++i) {
      const int t = pos + i - delay;
      const float g = env.gain(
          std::max(std::abs(ref.sample(0, t)), std::abs(ref.sample(1, t))), t);
      for (int ch = 0; ch < 2; ++ch) {
        const float main = block.getSample(ch, i);
        if (main != ref.sample(ch, t)) {
          std::cerr << "Main mismatch at " << pos + i << " channel " << ch
                    << " got " << main << " expected " << ref.sample(ch, t)
                    << std::endl;
          throw std::runtime_error("Incorrect Main alignment");
        }
        const int raw = t + 127;
        const float d = g * ref.stem(0, ch, raw), b = g * ref.stem(1, ch, raw),
                    v = g * ref.stem(2, ch, raw);
        const float other = g * ref.stem(3, ch, raw) + (1.f - g) * main;
        const float expected[]{d, b, v, other};
        double sum = 0;
        int active = 1;
        for (int bus = 1; bus < 5; ++bus) {
          if (bus == disabled)
            continue;
          const int source = map[bus - 1];
          const float x = block.getSample(2 * active++ + ch, i);
          require(std::isfinite(x), "Non-finite stem");
          sum += x;
          const double diff = static_cast<double>(x) - expected[source];
          peak = std::max(peak, std::abs(diff));
          err[source] += diff * diff;
          signal[source] +=
              static_cast<double>(expected[source]) * expected[source];
          output.push_back(x);
        }
        if (disabled < 0)
          sumPeak = std::max(sumPeak, std::abs(sum - main));
      }
    }
    pos += n;
  }
  std::cout << "Peak PyTorch difference " << peak << ", reconstruction "
            << sumPeak << ", signal/error dB";
  for (int j = 0; j < 4; ++j)
    if (signal[j] > 0)
      std::cout << " "
                << 10. * std::log10(signal[j] / std::max(1.e-24, err[j]));
  std::cout << std::endl;
  require(sumPeak < 1.e-6, "Stem sum differs from Main");
  require(peak < .001, "Waveforms differ from the trained PyTorch estimates");
  for (int j = 0; j < 4; ++j)
    if (signal[j] > 0)
      require(err[j] < signal[j] * 1.e-4,
              "A stem differs by more than 1 percent RMS");
  return output;
}
}  // namespace check
