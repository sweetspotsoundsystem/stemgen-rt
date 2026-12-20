# Checking Balanced in a Mac DAW

Use the exact bundle being evaluated. Older runs of the independent model
have different processing, buffering and scheduling. A build-server timing
result only describes that runner.

1. Save the commit, archive SHA-256, macOS and DAW versions, computer model,
   interface, power mode and other active plug-ins. Follow the
   [installation guide](mac-installation.md).
2. Run the checks in Logic with the Audio Unit and in Ableton with the VST3.
   Set the session to 44.1 kHz and a fixed 128-sample buffer. Use one stereo
   song or a live mixer output and enable the four stem buses.
3. Check the host reports **127 samples PDC**. The total signal delay
   including the input block is **255 samples (5.782 ms)**. Verify Main separately.
   Then mute Main and listen to each stem and to their sum.
4. Monitor the live input with the transport stopped and running. Play
   continuously for 30 minutes with real transitions, low-level sections,
   cuts, isolated instruments and full mixes. Record the DAW overload
   count and the editor's live fallback samples before and after. The
   latter resets on preparation and cannot detect a missed driver deadline.
5. Check seek, loop, bypass, stop/start and session save/reopen. Note the
   trigger and audible effect of any gap, shifted output, stuck stem or
   recurrent artifact. Record intentional dry fallback separately.
6. Repeat at the actual performance load. Record additional instances or
   effects if used. Keep evidence for the two formats separate. Mark
   installation, numerical tests, deadline tests and listening individually.

Use `./scripts/qualify-macos.sh /absolute/new-directory` for an additional
paced host check on the same machine. It loads the built VST3 directly and
checks the Audio Unit bundle contents and signature. Only a DAW run checks
the installed audio-device path.
