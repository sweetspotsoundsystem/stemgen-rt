# StemgenRT

StemgenRT separates **one stereo mixer output** into Drums, Bass, Other and
Vocals in real time. Version 0.9.0 uses **Balanced** automatically. The
plug-in name, VST3 class ID, Audio Unit manufacturer and plug-in code, and
output order stay the same. The complete bundle replaces the earlier
plug-in. Its recurrent state and weight files have changed.

Download the [Apple Silicon AU or VST3 and Windows VST3](https://github.com/sweetspotsoundsystem/stemgen-rt/releases/tag/v0.9.0).
The [Balanced weights](licenses/WEIGHTS-LICENSE.md) use **CC BY-NC-SA 4.0**.
The Mac test builds are ad-hoc signed and unnotarized. See the
[installation guide](docs/mac-installation.md) before using them.

## Set up a live mixer feed

1. Set the audio interface and host to **44.1 kHz** with a **fixed
   128-sample buffer**. Insert one instance on the stereo input.
2. Route the stereo outputs to individual channels. Their order is Main,
   Drums, Bass, Other, Vocals. Main always carries the delayed full mix.
   Mute Main when listening to the four stems together to avoid doubling
   the input.
3. Check that the editor says **Separating live audio** and audition each
   output. Test the complete set on the target computer before a show.

The plug-in receives 128 samples at a time. The separated output trails the
input by 127 samples, which is the live latency reported to the host for
plug-in delay compensation (PDC). Acquisition plus alignment is
**255 samples or 5.782 ms**. Audio interface I/O, further host buffering and
other effects can add latency. The processing deadline is **2.9025 ms per
callback**. A low signal delay alone cannot guarantee uninterrupted audio.

Other sample rates, unsupported live buffer sizes or missing weights leave
the full mix on Main and Other. The three learned outputs go silent. The
editor shows the cause. A live interruption clears the affected model
history. The fallback counter records unexpected dry samples in a live
session. It cannot see audio driver overruns. Offline rendering prepared at
44.1 kHz accepts varying block sizes and reports 254 samples of PDC.

## Compatibility

| Target | Formats | Requirements |
| --- | --- | --- |
| Windows x64 | VST3 | AVX2, FMA, F16C and OS support for AVX state |
| Apple Silicon | Audio Unit, VST3 | arm64, macOS 14 or later |

Keep the entire `StemgenRT.vst3` or `StemgenRT.component` folder intact.
The plug-in reads its own authenticated native model files. It needs no
Python installation, network connection, GPU or ONNX Runtime during playback.
Close the DAW before replacing the previous bundle. Keep a backup outside
plug-in scan paths. Avoid duplicate installations at the user and system levels.

See the [model and playback evidence](model/README.md),
[macOS installation notes](docs/mac-installation.md),
[M4 DAW checklist](docs/m4-final-daw-checks.md) and
[Windows validation notes](docs/windows-debugging.md). The macOS build is
ad-hoc signed by default. The Windows build is unsigned. Physical M4, M4 Pro,
audio-interface and installed DAW qualification remain open.

## Build and test

Use a fresh build directory, CMake 3.24 or newer, Ninja, Python 3.12 and a
C++20 toolchain. Use the x64 MSVC developer shell on Windows or native Xcode
tools on macOS. Cloning with `GIT_LFS_SKIP_SMUDGE=1` skips historical graphs.
The default build never uses those graphs.

```sh
python scripts/verify-training-source.py
python scripts/download-balanced-model.py --archive /path/to/balanced-native.zip
cmake --preset release
cmake --build --preset release --parallel 4
ctest --preset release
python -m unittest discover -s scripts/tests -v
```

Use the [native model archive](https://github.com/sweetspotsoundsystem/StemgenRT-5.8/releases/download/v0.9.0/balanced-native.zip).
Running the importer without `--archive` downloads and verifies the pinned
version automatically. With the complete source
archive, run these commands in `stemgenrt` and pass
`-DJUCE_ROOT=/absolute/path/to/JUCE` at configure time to use the supplied
JUCE 8.0.11 source. Otherwise CMake downloads that pinned revision.

On macOS, install a tested build with `./scripts/install-plugins.sh --release`.
On Windows use `.\scripts\install-plugins.ps1 -Release`. Both installers stage
and check complete bundles. For an isolated macOS VST3 timing run, use
`./scripts/qualify-macos.sh /absolute/path/to/new-evidence-directory`.
To transfer an offline kit to a Mac, run
`./scripts/package-macos-handoff.sh /absolute/new-kit /path/to/balanced-native.zip`
from a clean checkout with pinned JUCE under `libs/juce`. This includes
weights, so observe the release's distribution terms.

The test host checks PyTorch agreement, live and offline alignment,
monitoring while stopped, seek recovery, bypass, invalid input, individual
output buses, and missing or damaged weights.

## Model and training source

The specialists start from the earlier Drums, Bass and Vocals models.
Joint training updates all three and a small attention stage that compares
estimates in 32 frequency bands. The correction uses the current input and
history. Other is reconstructed from Main and the three retained estimates.
The [complete training distribution](model/training-source/README.md)
includes data processing, objectives, checkpoint recovery, evaluation,
native export, ONNX export and tests. See the
[public training repository](https://github.com/sweetspotsoundsystem/StemgenRT-5.8)
for development history.

For historical reproduction only, `-DSTEMGENRT_LEGACY_INDEPENDENT=ON` selects
the earlier independent ONNX code with its own Git LFS graphs and runtime.
Older [worker results](docs/parallel-workers.md) apply to that implementation.

## Distribution

See [software and JUCE notices](licenses/README.txt) and the separate
[weights notice](licenses/WEIGHTS-LICENSE.md). Original code is MIT.
The JUCE-linked open-source binaries use the AGPLv3 route. Distribute the
matching source archive alongside binaries. Generate it from the committed
tree with `python scripts/package-source.py --juce-source libs/juce --output
StemgenRT-Source.tar.gz`. It contains the plug-in, JUCE and training
sources. The weight archive is separate.
