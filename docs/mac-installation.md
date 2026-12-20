# macOS installation and signing status

Use Apple Silicon, macOS 14 or later, stereo 44.1 kHz and fixed 128-sample live buffers. Current CI candidates are
ad-hoc signed test builds. They are **not Developer ID signed or notarized**;
macOS may refuse to load an internet-downloaded candidate. Do not advertise these
as a frictionless public installer. Do not disable Gatekeeper globally.

Close Logic/Ableton before installation. Replace the complete `StemgenRT.component`
in `~/Library/Audio/Plug-Ins/Components` and/or complete `StemgenRT.vst3` in
`~/Library/Audio/Plug-Ins/VST3`, retaining the old bundles outside the scan folders
for rollback. Avoid simultaneously installed system-wide and user copies.
For source builds use `scripts/install-plugins.sh --release`, which validates
and seals complete bundles. Restart the host and rescan if necessary.

For a downloaded ad-hoc candidate that is blocked, verify the supplied checksum
and origin first. Follow Apple's per-application security approval guidance where
available; if the host offers no approval path for the plugin, use a local source
build for testing. Signing and notarization are still required for the intended
broad launch. See [Apple's Developer ID guidance](https://developer.apple.com/developer-id/).

For a Developer ID distribution, store notarization credentials in a
local keychain profile using `xcrun notarytool store-credentials`. Keep
credentials out of version control. The native verifier checks the
model before signing with timestamps and hardened runtime.

```sh
bash scripts/notarize-macos.sh build-release 'Developer ID Application: Name (TEAM)' \
  profile-name /path/to/new/StemgenRT-macOS.dmg
```

The script creates a disk image, requires an accepted notarization result,
staples and validates its ticket, and records the final image hash. Preserve the
JSON receipt and ship the matching CI source archive alongside the image. The
script has not been exercised with a Developer ID identity yet; test the exact
downloaded final image on a separate Mac before announcing notarized availability.
