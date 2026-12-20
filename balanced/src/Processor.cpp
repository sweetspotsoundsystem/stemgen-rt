#include "Engine.h"
#include "Identity.h"
#include "BinaryData.h"
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_cryptography/juce_cryptography.h>

#if JUCE_WINDOWS
#include <intrin.h>
#endif
#include <atomic>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace balanced {
namespace {
enum class Status {
  idle,
  active,
  render,
  rate,
  block,
  cpu,
  model,
  gap,
  bypass
};
static_assert(std::atomic<Status>::is_always_lock_free);
static_assert(std::atomic<bool>::is_always_lock_free);
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

bool supportedProcessor() noexcept {
#if JUCE_WINDOWS
  int info[4]{};
  __cpuid(info, 0);
  if (info[0] < 7)
    return false;
  __cpuidex(info, 1, 0);
  // FMA, OSXSAVE, AVX, F16C and XMM/YMM state saved by the OS.
  constexpr int need = (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29);
  if ((info[2] & need) != need || (_xgetbv(0) & 6) != 6)
    return false;
  __cpuidex(info, 7, 0);
  return (info[1] & (1 << 5)) != 0;
#else
  return true;
#endif
}

std::string readChecked(const juce::File& directory, const FileIdentity& id) {
  juce::FileInputStream stream(directory.getChildFile(id.name));
  if (!stream.openedOk() ||
      stream.getTotalLength() != static_cast<juce::int64>(id.bytes))
    throw std::runtime_error("Missing or truncated model file");
  std::string data(id.bytes, '\0');
  if (stream.read(data.data(), static_cast<int>(id.bytes)) !=
          static_cast<int>(id.bytes) ||
      juce::SHA256(data.data(), data.size()).toHexString() != id.sha256)
    throw std::runtime_error("Wrong model file");
  return data;
}

std::unique_ptr<Kernel> openModel() {
  auto base = juce::File::getSpecialLocation(juce::File::currentExecutableFile)
                  .getParentDirectory();
#if JUCE_MAC || !JucePlugin_Build_Standalone
  base = base.getParentDirectory();
#else
  if (!juce::JUCEApplicationBase::isStandaloneApp())
    base = base.getParentDirectory();
#endif
  const auto dir = base.getChildFile("Resources").getChildFile("Balanced");
  readChecked(dir, kManifest);
  // Parse exactly the bytes that were hashed. Opening a second time would
  // allow a replacement file to be used after verification.
  std::istringstream network(readChecked(dir, kNetwork), std::ios::binary);
  std::istringstream head(readChecked(dir, kHead), std::ios::binary);
  auto kernel = makeKernel(network, head);
  // First-touch all state and math code outside the real-time callback.
  std::array<float, 2 * kHop> zero{};
  std::array<float, 8 * kHop> result{};
  if (!kernel->run(zero.data(), result.data()))
    throw std::runtime_error("Model self-test failed");
  kernel->reset();
  return kernel;
}

class Separator final : public juce::AudioProcessor {
public:
  Separator()
      : juce::AudioProcessor(
            BusesProperties()
                .withInput("Input", juce::AudioChannelSet::stereo(), true)
                .withOutput("Main", juce::AudioChannelSet::stereo(), true)
                .withOutput("Drums", juce::AudioChannelSet::stereo(), true)
                .withOutput("Bass", juce::AudioChannelSet::stereo(), true)
                .withOutput("Other", juce::AudioChannelSet::stereo(), true)
                .withOutput("Vocals", juce::AudioChannelSet::stereo(), true)) {
    setLatencySamples(kAlign);
  }
  const juce::String getName() const override { return JucePlugin_Name; }
  bool acceptsMidi() const override { return false; }
  bool producesMidi() const override { return false; }
  int getNumPrograms() override { return 1; }
  int getCurrentProgram() override { return 0; }
  void setCurrentProgram(int) override {}
  const juce::String getProgramName(int) override { return {}; }
  void changeProgramName(int, const juce::String&) override {}
  void getStateInformation(juce::MemoryBlock& dest) override { dest.reset(); }
  void setStateInformation(const void*, int) override { reset(); }
  double getTailLengthSeconds() const override {
    return static_cast<double>(getLatencySamples()) / kRate;
  }
  bool isBusesLayoutSupported(const BusesLayout& layout) const override {
    if (layout.inputBuses.size() != 1 || layout.outputBuses.size() != 5 ||
        layout.getMainInputChannelSet() != juce::AudioChannelSet::stereo() ||
        layout.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
      return false;
    for (int i = 1; i < 5; ++i) {
      const auto& bus = layout.outputBuses.getReference(i);
      if (!bus.isDisabled() && bus != juce::AudioChannelSet::stereo())
        return false;
    }
    return true;
  }
  void prepareToPlay(double rate, int frames) override {
    Mode mode = Mode::dry;
    std::unique_ptr<Kernel> kernel;
    if (rate != kRate)
      prepared_ = Status::rate;
    else if (!isNonRealtime() && frames != kHop)
      prepared_ = Status::block;
    else if (!supportedProcessor())
      prepared_ = Status::cpu;
    else {
      try {
        kernel = openModel();
        mode = isNonRealtime() ? Mode::render : Mode::live;
        prepared_ = mode == Mode::render ? Status::render : Status::active;
      } catch (...) {
        prepared_ = Status::model;
      }
    }
    engine_.prepare(std::move(kernel), mode);
    setLatencySamples(engine_.latency());
    fallback_.store(0, std::memory_order_relaxed);
    resetRequested_.store(false);
    havePosition_ = false;
    status_.store(prepared_);
  }
  void releaseResources() override {
    engine_.prepare({}, Mode::dry);
    prepared_ = Status::idle;
    status_.store(prepared_);
    havePosition_ = false;
  }
  void reset() override { resetRequested_.store(true); }
  using AudioProcessor::processBlock;
  using AudioProcessor::processBlockBypassed;
  void processBlock(juce::AudioBuffer<float>& buffer,
                    juce::MidiBuffer&) override {
    run(buffer, false);
  }
  void processBlockBypassed(juce::AudioBuffer<float>& buffer,
                            juce::MidiBuffer&) override {
    run(buffer, true);
  }
  Status status() const noexcept { return status_.load(); }
  std::uint64_t fallbackSamples() const noexcept {
    return fallback_.load(std::memory_order_relaxed);
  }
  bool hasEditor() const override { return true; }
  juce::AudioProcessorEditor* createEditor() override;

private:
  // Preserve state during a blend or crossfade on a continuous mixer feed.
  // A host discontinuity invalidates both the dry line and the recurrent state.
  bool discontinuity(int frames) {
    const bool requested = resetRequested_.exchange(false);
    bool seek = false;
    if (auto* playhead = getPlayHead()) {
      if (auto pos = playhead->getPosition()) {
        if (const auto time = pos->getTimeInSamples()) {
          const bool playing = pos->getIsPlaying();
          if (havePosition_) {
            if (playing)
              seek = !wasPlaying_ || *time != next_;
            else if (!wasPlaying_)
              // A host monitoring live input while stopped may freeze
              // the transport or continue advancing its sample counter.
              seek = *time != last_ && *time != next_;
          }
          last_ = next_ = *time;
          if (*time <= std::numeric_limits<juce::int64>::max() - frames)
            next_ += frames;
          wasPlaying_ = playing;
          havePosition_ = true;
          return requested || seek;
        }
      }
    }
    havePosition_ = false;
    return requested;
  }

  void run(juce::AudioBuffer<float>& buffer, bool bypass) {
    juce::ScopedNoDenormals scoped;
    const int frames = buffer.getNumSamples();
    if (frames <= 0)
      return;
    if (discontinuity(frames))
      engine_.reset();
    Buses outputs{};
    int channel = 0;
    for (int bus = 0; bus < 5; ++bus) {
      if (!getChannelCountOfBus(false, bus))
        continue;
      if (channel + 2 > buffer.getNumChannels()) {
        buffer.clear();
        engine_.reset();
        status_.store(Status::gap);
        return;
      }
      for (auto& output : outputs[static_cast<std::size_t>(bus)])
        output = buffer.getWritePointer(channel++);
    }
    const bool liveAfterRender =
        prepared_ == Status::render && !isNonRealtime();
    const bool good =
        engine_.process(outputs, frames, bypass || liveAfterRender);
    // Count only an unexpected dry block in a prepared live session.
    // Hardware deadline misses cannot be measured by this counter.
    if (!good && prepared_ == Status::active && !bypass)
      fallback_.store(fallbackSamples() + static_cast<std::uint64_t>(frames),
                      std::memory_order_relaxed);
    auto state = prepared_;
    if (bypass)
      state = Status::bypass;
    else if (liveAfterRender || (prepared_ == Status::active && frames != kHop))
      state = Status::block;
    else if (!good && (state == Status::render || state == Status::active))
      state = Status::gap;
    status_.store(state);
  }

  Engine engine_;
  std::atomic<Status> status_{Status::idle};
  std::atomic<std::uint64_t> fallback_{0};
  std::atomic<bool> resetRequested_{false};
  Status prepared_{Status::idle};
  bool havePosition_{false}, wasPlaying_{false};
  juce::int64 last_{}, next_{};
};

class Panel final : public juce::AudioProcessorEditor, private juce::Timer {
public:
  explicit Panel(Separator& owner)
      : juce::AudioProcessorEditor(owner), owner_(owner) {
    logo_ = juce::ImageCache::getFromMemory(Artwork::logo_png,
                                            Artwork::logo_pngSize);
    setSize(340, 344);
    startTimerHz(8);
  }
  void paint(juce::Graphics& g) override {
    const auto status = owner_.status();
    const bool ready = status == Status::active || status == Status::render;
    const bool idle = status == Status::idle || status == Status::bypass;
    g.fillAll(juce::Colour(0xff101112));
    if (logo_.isValid())
      g.drawImageWithin(logo_, 85, 8, 170, 170,
                        juce::RectanglePlacement::centred);
    g.setColour(juce::Colour(0xfff4f5f5));
    g.setFont(juce::FontOptions(22.f, juce::Font::bold));
    g.drawText("StemgenRT", 0, 174, getWidth(), 32,
               juce::Justification::centred);
    g.setColour(juce::Colour(0xffafb5b9));
    g.setFont(juce::FontOptions(14.f));
    g.drawText("Balanced   /   44.1 kHz", 0, 206, getWidth(), 22,
               juce::Justification::centred);
    g.setColour(juce::Colour(0xff272a2e));
    g.fillRoundedRectangle(16.f, 242.f, 308.f, 62.f, 10.f);
    g.setColour(juce::Colour(ready  ? 0xff86e5bd
                             : idle ? 0xffd0d4d7
                                    : 0xffffc172));
    const char* message = "";
    switch (status) {
      case Status::active:
        message = "Separating live audio";
        break;
      case Status::render:
        message = "Rendering offline";
        break;
      case Status::rate:
        message = "Set the host to 44.1 kHz";
        break;
      case Status::block:
        message = "Use fixed 128-sample buffers";
        break;
      case Status::cpu:
        message = "Unsupported processor";
        break;
      case Status::model:
        message = "Check the model files";
        break;
      case Status::idle:
        message = "Waiting for audio";
        break;
      case Status::gap:
        message = "Stream interrupted";
        break;
      case Status::bypass:
        message = "Bypassed";
        break;
    }
    g.drawText(message, 16, 249, 308, 23, juce::Justification::centred);
    const auto text =
        status == Status::active ? "5.78 ms signal delay   /   127 samples PDC"
        : status == Status::render ? "254 samples PDC"
        : status == Status::idle   ? "One stereo input   /   Four stereo stems"
                                   : "Full mix on Main and Other";
    g.setColour(juce::Colour(0xffc3c8ca));
    g.setFont(juce::FontOptions(13.f));
    g.drawText(text, 16, 273, 308, 21, juce::Justification::centred);
    const auto fallback = owner_.fallbackSamples();
    g.setColour(fallback ? juce::Colour(0xffffc172) : juce::Colour(0xffafb5b9));
    g.drawText("Live fallback samples   " +
                   juce::String(static_cast<juce::int64>(fallback)),
               16, 309, 308, 22, juce::Justification::centred);
  }

private:
  void timerCallback() override {
    if (last_ != owner_.status() || lastCount_ != owner_.fallbackSamples()) {
      last_ = owner_.status();
      lastCount_ = owner_.fallbackSamples();
      repaint();
    }
  }
  juce::Image logo_;
  Separator& owner_;
  Status last_{Status::idle};
  std::uint64_t lastCount_{};
};
juce::AudioProcessorEditor* Separator::createEditor() {
  return new Panel(*this);
}
}  // namespace
}  // namespace balanced

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
  return new balanced::Separator();
}
