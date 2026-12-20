#pragma once

#include "Host.h"
#include <chrono>
#include <thread>

#if JUCE_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <avrt.h>
#include <fcntl.h>
#include <io.h>
#endif

namespace check {
using TimerClock = std::chrono::steady_clock;

// The synthetic host owns callback scheduling. The plug-in configures
// only its own helper threads. It never changes the host thread policy.
class Scheduler {
public:
  Scheduler() {
#if JUCE_WINDOWS
    timer_ = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002,
                                    TIMER_MODIFY_STATE | SYNCHRONIZE);
    require(timer_ != nullptr, "High-resolution timer unavailable");
    DWORD task = 0;
    ticket_ = AvSetMmThreadCharacteristicsW(L"Pro Audio", &task);
    if (!ticket_) {
      CloseHandle(timer_);
      throw std::runtime_error("MMCSS Pro Audio unavailable");
    }
#endif
  }
  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;
  ~Scheduler() {
#if JUCE_WINDOWS
    AvRevertMmThreadCharacteristics(ticket_);
    CloseHandle(timer_);
#endif
  }
  void arrive(TimerClock::time_point due) {
    using namespace std::chrono;
    const auto wake = due - microseconds(350);
#if JUCE_WINDOWS
    const auto ns =
        duration_cast<nanoseconds>(wake - TimerClock::now()).count();
    if (ns > 10000) {
      LARGE_INTEGER wait{};
      wait.QuadPart = -(ns / 100);
      require(SetWaitableTimerEx(timer_, &wait, 0, nullptr, nullptr, nullptr,
                                 0) != 0,
              "Timer configuration failure");
      require(WaitForSingleObject(timer_, 1000) == WAIT_OBJECT_0,
              "Timer wait failure");
    }
#else
    std::this_thread::sleep_until(wake);
#endif
    while (TimerClock::now() < due) {
#if JUCE_WINDOWS
      YieldProcessor();
#endif
    }
  }

private:
#if JUCE_WINDOWS
  HANDLE timer_{};
  HANDLE ticket_{};
#endif
};

// Optionally replay an in-memory stereo mix with four reference stems. The
// binary input contains [hop,2,128] followed by [hop,4,2,128] float32 samples.
// Reference order is drums, bass, vocals, other. No recordings are written.
inline int pace(Host& app,
                const Reference& ref,
                int count,
                bool fromPipe,
                int original = 0,
                int passes = 1) {
  using namespace std::chrono;
  require(count > 1 && count <= 1000000, "Invalid callback count");
  require(passes >= 1 && passes <= (fromPipe ? 10 : 1),
          "Invalid number of playback passes");
  if (fromPipe)
    require(count <= 300000 && original > 0 && original <= count * hop &&
                (original + hop - 1) / hop + 1 == count,
            "Too many reference frames");
  // Store one reference cycle. Keep playing continuously between cycles,
  // including the original zero padding and one drain block.
  const auto samples = fromPipe ? static_cast<std::size_t>(count) * hop
                                : static_cast<std::size_t>(length);
  const auto cycle = count;
  count *= passes;
  const auto n = static_cast<std::size_t>(count);
  std::vector<float> input(samples * 2), target(fromPipe ? samples * 8 : 0);
  if (fromPipe) {
#if JUCE_WINDOWS
    require(_setmode(_fileno(stdin), _O_BINARY) != -1,
            "Cannot open binary input");
#endif
    auto read = [](std::vector<float>& x) {
      std::cin.read(reinterpret_cast<char*>(x.data()),
                    static_cast<std::streamsize>(x.size() * sizeof(float)));
      require(std::cin.good() &&
                  std::all_of(x.begin(), x.end(),
                              [](float v) { return std::isfinite(v); }),
              "Incomplete or non-finite replay");
    };
    read(input);
    read(target);
  } else {
    for (int t = 0; t < length; ++t)
      for (int c = 0; c < 2; ++c)
        input[(t / hop * 2 + c) * hop + t % hop] = ref.sample(c, t);
  }
  app.prepare();
  Block block(10, hop);
  std::array<std::array<float, hop>, 10> capture{};
  std::vector<double> work(n), total(n), arrival(n);
  constexpr int bus[]{1, 2, 4, 3};
  std::array<double, 4> power{}, error{};
  double mainPeak = 0, sumPeak = 0, retained = 0;
  int late = 0, slow = 0, streak = 0, longest = 0, drop = 0;
  bool finite = true;
  auto timeFor = [](int i) {
    return nanoseconds(static_cast<long long>(i) * hop * 1000000000LL / rate);
  };
  auto ms = [](auto span) {
    return duration<double, std::milli>(span).count();
  };
  std::exception_ptr failure;
  auto render = [&] {
    try {
      Scheduler scheduler;
      juce::ScopedNoDenormals denormals;
      const auto start = TimerClock::now() + milliseconds(10);
      for (int i = 0; i < count; ++i) {
        const auto due = start + timeFor(i);
        const auto next = start + timeFor(i + 1);
        scheduler.arrive(due);
        const auto begin = TimerClock::now();
        const auto base = static_cast<std::size_t>(i) * hop % samples;
        for (int ch = 0; ch < 2; ++ch)
          block.copyFrom(ch, 0, input.data() + base * 2 + ch * hop, hop);
        app.run(block);
        for (int ch = 0; ch < 10; ++ch)
          std::copy_n(block.getReadPointer(ch), hop, capture[ch].begin());
        const auto end = TimerClock::now();
        work[i] = ms(end - begin);
        total[i] = ms(end - due);
        arrival[i] = ms(begin - due);
        if (end - begin > next - due)
          ++slow;
        if (end > next) {
          ++late;
          longest = std::max(longest, ++streak);
        } else
          streak = 0;
        bool active = false, fullMix = false;
        for (int j = 0; j < hop; ++j) {
          const auto t = static_cast<long long>(i) * hop + j - 127;
          const auto src = static_cast<std::size_t>(std::max(0LL, t)) % samples;
          for (int c = 0; c < 2; ++c) {
            const double main = capture[c][j];
            const double dry =
                t < 0 ? 0. : input[(src / hop * 2 + c) * hop + src % hop];
            mainPeak = std::max(mainPeak, std::abs(main - dry));
            double sum = 0;
            for (int stem = 0; stem < 4; ++stem) {
              const double separated = capture[bus[stem] * 2 + c][j];
              sum += separated;
              if (stem != 3) {
                retained += separated * separated;
                active = active || separated != 0;
              }
              if (fromPipe && t >= 0 &&
                  src < static_cast<std::size_t>(original)) {
                const double x =
                    target[((src / hop * 4 + stem) * 2 + c) * hop + src % hop];
                power[stem] += x * x;
                error[stem] += (x - separated) * (x - separated);
              }
            }
            finite = finite && std::isfinite(main) && std::isfinite(sum);
            fullMix = fullMix || std::abs(main) > .001;
            sumPeak = std::max(sumPeak, std::abs(sum - main));
          }
        }
        if (fullMix && !active)
          ++drop;
      }
    } catch (...) {
      failure = std::current_exception();
    }
  };
  std::thread playback(render);
  playback.join();
  if (failure)
    std::rethrow_exception(failure);
  const auto peak = static_cast<int>(
      std::max_element(total.begin(), total.end()) - total.begin());
  std::cout << "callbacks " << count << " slow " << slow << " late " << late
            << " longest " << longest << " worst_index " << peak
            << " worst_work_ms " << work[peak] << " worst_start_ms "
            << arrival[peak] << std::endl;
  if (passes > 1) {
    for (int pass = 0; pass < passes; ++pass) {
      const int first = pass * cycle;
      int missed = 0, over = 0;
      for (int i = first; i < first + cycle; ++i) {
        const auto limit = ms(timeFor(i + 1) - timeFor(i));
        if (total[i] > limit)
          ++missed;
        if (work[i] > limit)
          ++over;
      }
      std::cout << "pass " << pass + 1 << " slow " << over << " late " << missed
                << std::endl;
    }
  }
  auto statistics = [&](const char* name, std::vector<double>& data) {
    std::sort(data.begin(), data.end());
    std::cout << name << "_ms p50 " << data[n / 2] << " p99 "
              << data[n * 99 / 100] << " p999 " << data[n * 999 / 1000]
              << " max " << data.back() << std::endl;
  };
  statistics("callback", work);
  statistics("arrival", arrival);
  statistics("total", total);
  std::cout << "main_error " << mainPeak << " sum_error " << sumPeak
            << " dry_only_loud_hops " << drop << std::endl;
  if (fromPipe) {
    double totalEnergy = 0, totalError = 0;
    for (int j = 0; j < 4; ++j) {
      totalEnergy += power[j];
      totalError += error[j];
      std::cout << "stem " << j << " energy " << power[j] << " error "
                << error[j] << " waveform_dB "
                << 10. * std::log10(power[j] / error[j]) << std::endl;
    }
    std::cout.precision(12);
    std::cout << "pooled_waveform_dB "
              << 10. * std::log10(totalEnergy / totalError) << std::endl;
  }
  require(
      finite && mainPeak == 0 && sumPeak < 1.e-5 && retained > 0 && drop == 0,
      "Invalid timed audio");
  return late == 0 ? 0 : 2;
}
}  // namespace check
