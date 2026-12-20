#include "Host.h"
#include "Pace.h"
#include <limits>

namespace check {
void correctness(Host& app, const Reference& ref) {
  app.prepare();
  const auto actual = compare(app, ref, false);
  app.clock.frame = 321;
  const auto seek = compare(app, ref, false);
  require(actual == seek, "Transport seek failed to reset state");
  app.prepare();
  require(compare(app, ref, false) == actual,
          "Reprepare did not reproduce samples");
  for (bool advancing : {false, true}) {
    app.prepare();
    app.clock.playing = false;
    app.clock.advancing = advancing;
    require(compare(app, ref, false) == actual,
            "Monitoring with transport stopped reset the live input");
    app.clock.frame = 321;
    require(compare(app, ref, false) == actual,
            "Stopped transport seek did not reset state");
  }
  app.prepare(511, rate, true);
  compare(app, ref, true);
  for (int disabled = 1; disabled < 5; ++disabled) {
    app.prepare(hop, rate, false, disabled);
    compare(app, ref, false, disabled);
  }

  app.prepare();
  Block b(10, hop);
  ref.fill(b, 0);
  b.setSample(0, 7, std::numeric_limits<float>::quiet_NaN());
  b.setSample(1, 16, std::numeric_limits<float>::infinity());
  app.run(b);
  fallback(b);
  ref.fill(b, hop);
  app.run(b);
  require(b.getSample(0, 6) == 0.f && b.getSample(1, 15) == 0.f,
          "Invalid input reached Main");
  ref.fill(b, 2 * hop);
  app.run(b, true);
  fallback(b);
  Block partial(10, 79);
  ref.fill(partial, 3 * hop);
  app.run(partial);
  fallback(partial);
  for (int ch = 0; ch < 2; ++ch)
    for (int i = 0; i < 79; ++i)
      require(partial.getSample(ch, i) == ref.sample(ch, 3 * hop + i - 127),
              "Gap shifted the dry mix");
  ref.fill(b, 3 * hop + 79);
  app.run(b);
  for (int ch = 0; ch < 2; ++ch)
    for (int i = 0; i < 127; ++i)
      require(b.getSample(2 + ch, i) == 0 &&
                  b.getSample(6 + ch, i) == b.getSample(ch, i),
              "Stale state after recovery");
  app.prepare(hop, 48000);
  ref.fill(b, 0);
  app.run(b);
  fallback(b);
  app.prepare(256);
  Block large(10, 256);
  ref.fill(large, 0);
  app.run(large);
  fallback(large);
  app.prepare();
  require(compare(app, ref, false) == actual,
          "Fallback state leaked into new playback");
  std::cout << "PASS live rendering, offline partitions, seek, reset, buses, "
               "non-finite input, fallback and recovery"
            << std::endl;
}

void unavailable(Host& app, const Reference& ref) {
  app.prepare();
  for (int i = 0; i < 16; ++i) {
    Block b(10, hop);
    ref.fill(b, i * hop);
    app.run(b);
    fallback(b);
    for (int j = 0; j < hop; ++j)
      for (int ch = 0; ch < 2; ++ch)
        require(b.getSample(ch, j) == ref.sample(ch, i * hop + j - 127),
                "Missing-model dry delay differs");
  }
  std::cout << "PASS unavailable weights leave the complete delayed mix"
            << std::endl;
}
}  // namespace check

int main(int argc, char** argv) {
  try {
    juce::ScopedJuceInitialiser_GUI gui;
    check::require(argc >= 4,
                   "PlaybackCheck bundle.vst3 fixture.bin "
                   "check|unavailable|pace N|stream N FRAMES [PASSES]");
    check::Reference ref(juce::File::getCurrentWorkingDirectory().getChildFile(
        juce::String::fromUTF8(argv[2])));
    check::Host app(juce::File::getCurrentWorkingDirectory().getChildFile(
        juce::String::fromUTF8(argv[1])));
    const std::string mode(argv[3]);
    if (mode == "pace" && argc == 5)
      return check::pace(app, ref, std::stoi(argv[4]), false);
    if (mode == "stream" && (argc == 6 || argc == 7))
      return check::pace(app, ref, std::stoi(argv[4]), true, std::stoi(argv[5]),
                         argc == 7 ? std::stoi(argv[6]) : 1);
    if (mode == "check")
      check::correctness(app, ref);
    else if (mode == "unavailable")
      check::unavailable(app, ref);
    else
      throw std::runtime_error("Unknown mode");
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "FAIL " << ex.what() << std::endl;
    return 1;
  }
}
