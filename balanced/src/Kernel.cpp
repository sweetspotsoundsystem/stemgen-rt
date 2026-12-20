#include "Engine.h"

#define STEMGENRT_MSVC_MATH 1
#include <fused_chain.h>
#include <juce_audio_basics/juce_audio_basics.h>

#if JUCE_WINDOWS
#include "StemgenRT/WindowsThreadPolicy.h"
#elif JUCE_MAC
#include <pthread/qos.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

namespace balanced {
namespace {
using Chain = stemgenrt::fused::Chain;
static_assert(Chain::frames == kHop && Chain::sample_rate == kRate &&
              Chain::delay == kLiveSamples &&
              Chain::output_values == 8 * kHop &&
              Chain::input_values == 2 * kHop);

// Ownership is single producer, single consumer. Only the helper can wait.
// Each job owns a complete copy of its input, recurrent state and scratch.
// An unavailable result costs a local branch, never a delayed audio block.
class Helper {
public:
  Helper(Chain& chain, int branch)
      : job_(chain, branch), thread_([this] { serve(); }) {}
  Helper(const Helper&) = delete;
  Helper& operator=(const Helper&) = delete;
  ~Helper() {
    status_.store(stop, std::memory_order_release);
    status_.notify_one();
    thread_.join();
  }

  bool send(Chain& chain, const float* block) {
    if (status_.load(std::memory_order_acquire) != ready)
      return false;
    chain.stage(job_, block);
    status_.store(busy, std::memory_order_release);
    status_.notify_one();
    return true;
  }

  void finish(Chain& chain, const float* block, bool sent) {
    chain.resolve(job_, block, [this, sent]() noexcept {
      return sent && status_.load(std::memory_order_acquire) == ready;
    });
  }

private:
  void serve() noexcept {
    juce::ScopedNoDenormals disableDenormals;
#if JUCE_WINDOWS
    audio_plugin::WindowsThreadPolicy policy;
    policy.start(true, AVRT_PRIORITY_NORMAL);
#elif JUCE_MAC
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    for (;;) {
      status_.wait(ready, std::memory_order_acquire);
      if (status_.load(std::memory_order_acquire) == stop)
        return;
      job_.compute();
      unsigned expected = busy;
      if (!status_.compare_exchange_strong(expected, ready,
                                           std::memory_order_release,
                                           std::memory_order_relaxed))
        return;
    }
  }

  static constexpr unsigned ready = 0, busy = 1, stop = 2;
  static_assert(std::atomic<unsigned>::is_always_lock_free);
  Chain::Job job_;
  std::atomic<unsigned> status_{ready};
  std::thread thread_;
};

class Native final : public Kernel {
public:
#if JUCE_WINDOWS
  static constexpr int bits = 16;
#else
  static constexpr int bits = 32;
#endif
  Native(std::istream& network, std::istream& head)
      : chain_(network, head, bits), bass_(chain_, 1), vocals_(chain_, 2) {}
  void reset() noexcept override { chain_.reset(); }
  bool run(const float* input, float* output) noexcept override {
    try {
      const bool sentBass = bass_.send(chain_, input);
      const bool sentVocals = vocals_.send(chain_, input);
      chain_.branch(0, input);
      bass_.finish(chain_, input, sentBass);
      vocals_.finish(chain_, input, sentVocals);
      chain_.join(input, output);
      return std::all_of(output, output + Chain::output_values,
                         [](float x) { return std::isfinite(x); });
    } catch (...) {
      return false;
    }
  }

private:
  // Reverse destruction order stops helpers before releasing FFT tables.
  Chain chain_;
  Helper bass_;
  Helper vocals_;
};
}  // namespace

std::unique_ptr<Kernel> makeKernel(std::istream& network, std::istream& head) {
  return std::make_unique<Native>(network, head);
}
}  // namespace balanced
