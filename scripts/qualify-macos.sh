#!/usr/bin/env bash
# Record the actual VST3 callback path on the machine running this script.
set -euo pipefail
umask 077
if [[ $# != 1 || "$1" != /* || -e "$1" || -L "$1" ]]; then
    echo "Usage: $0 /absolute/new-evidence-directory" >&2
    exit 2
fi
evidence="$1"
mkdir "$evidence"
exec > >(tee "$evidence/console.log") 2>&1
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || {
    echo "Run natively on Apple Silicon" >&2
    exit 2
}
juce="$PWD/libs/juce"
if [[ -f ../source-identity.json && ! -e .git ]]; then
    python3 scripts/package-source.py --verify-extracted > "$evidence/source.json"
    juce="$PWD/../JUCE"
else
    git rev-parse HEAD > "$evidence/source.txt"
    git diff --quiet HEAD -- || {
        echo "Commit the source to be measured first" >&2
        exit 2
    }
fi
{
    date -u
    cat "$evidence"/source.*
    sysctl -n machdep.cpu.brand_string
    sw_vers
    xcodebuild -version
    cmake --version
    python3 -V
} > "$evidence/environment.txt"
cat "$evidence/environment.txt"
python3 scripts/verify-training-source.py > "$evidence/training.json"
python3 scripts/download-balanced-model.py
cp balanced/model.json "$evidence/model.json"
build=$(mktemp -d "${TMPDIR:-/tmp}/stemgenrt-balanced.XXXXXX")
trap 'rm -rf -- "$build"' EXIT
cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DJUCE_ROOT="$juce" \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0
cmake --build "$build" -j 4 --config Release --target StemgenRT_VerifyMacBundles PlaybackCheck
if [[ "$juce" == "$PWD/libs/juce" ]]; then
    [[ "$(git -C "$juce" rev-parse HEAD)" == c352e2489000ffeb9e397051377d75eef2efe641 ]]
    git -C "$juce" diff --quiet HEAD --
fi
ctest --test-dir "$build" -C Release --output-on-failure --no-tests=error | tee "$evidence/ctest.log"
host="$build/plugin/PlaybackCheck_artefacts/Release/PlaybackCheck"
bundle="$build/plugin/AudioPlugin_artefacts/Release/VST3/StemgenRT.vst3"
component="$build/plugin/AudioPlugin_artefacts/Release/AU/StemgenRT.component"
fixture="$PWD/balanced/tests/fixtures/balanced-pytorch.bin"
for file in "$host" "$bundle/Contents/MacOS/StemgenRT" "$component/Contents/MacOS/StemgenRT"; do
    lipo "$file" -verify_arch arm64
    shasum -a 256 "$file" >> "$evidence/binaries.sha256"
done
"$host" "$bundle" "$fixture" check | tee "$evidence/waveform.log"
# 62,401 callbacks exercise just over three minutes at 44,100 / 128 Hz.
# PlaybackCheck returns a nonzero exit code for any late callback.
"$host" "$bundle" "$fixture" pace 62401 | tee "$evidence/pace.log"
grep -q '^callbacks 62401 slow 0 late 0 ' "$evidence/pace.log"
echo "VST3 host passed on this machine. Audio Unit playback and installed DAW performance remain unmeasured." \
    > "$evidence/STATUS"
(
    cd "$evidence"
    shasum -a 256 environment.txt training.json model.json binaries.sha256 ctest.log waveform.log pace.log STATUS > SHA256SUMS
    shasum -a 256 SHA256SUMS
) > "$evidence.SHA256SUMS.sha256"
cat "$evidence/STATUS"
