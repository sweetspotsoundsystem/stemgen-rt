#!/usr/bin/env bash
# Create a private, offline build kit from the exact published-source format.
set -euo pipefail
umask 077
if [[ $# != 2 || -e "$1" || -L "$1" || ! -f "$2" ]]; then
    echo "Usage: $0 NEW_DIRECTORY /path/to/balanced-native.zip" >&2
    exit 2
fi
mkdir "$1"
dest=$(cd "$1" && pwd)
cp "$2" "$dest/balanced-native.zip"
cd "$(dirname "$0")/.."
python3 scripts/verify-training-source.py
python3 - "$dest/balanced-native.zip" <<'PY'
import hashlib, json, sys
from pathlib import Path
record = json.loads(Path('balanced/model.json').read_bytes())['archive']
archive = Path(sys.argv[1])
with archive.open('rb') as stream:
    if (archive.stat().st_size != record['bytes'] or
            hashlib.file_digest(stream, 'sha256').hexdigest() != record['sha256']):
        raise SystemExit('Wrong native model archive')
PY
python3 scripts/package-source.py --juce-source libs/juce --output "$dest/StemgenRT-Source.tar.gz"
cp licenses/WEIGHTS-LICENSE.md "$dest/"
cat > "$dest/BUILD.txt" <<'GUIDE'
StemgenRT 0.9.0 for Apple Silicon

Keep the weights and bundled builds private unless distribution is authorized.
Use a Mac with Xcode tools, CMake 3.24+, Ninja and Python 3.12. Compare
the SHA256SUMS digest against the one from the machine that made this kit.
In a new directory containing the kit, run the following commands.

    shasum -a 256 -c SHA256SUMS
    tar -xzf StemgenRT-Source.tar.gz
    cd stemgenrt
    python3 scripts/package-source.py --verify-extracted
    python3 scripts/verify-training-source.py
    python3 scripts/download-balanced-model.py --archive ../balanced-native.zip
    cmake --preset release -DJUCE_ROOT="$PWD/../JUCE"
    cmake --build --preset release --parallel 4
    ctest --preset release

For a paced test of the VST3 on this machine, run the following command.

    ./scripts/qualify-macos.sh "$PWD/../evidence"

Read README.md and docs/m4-final-daw-checks.md before installing. Close
your DAW and preserve your previous installation before using
./scripts/install-plugins.sh --release. This kit installs nothing automatically.
GUIDE
(
    cd "$dest"
    shasum -a 256 BUILD.txt WEIGHTS-LICENSE.md StemgenRT-Source.tar.gz balanced-native.zip > SHA256SUMS
    shasum -a 256 -c SHA256SUMS
    shasum -a 256 SHA256SUMS
)
