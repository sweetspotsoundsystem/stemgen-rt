# Balanced model and timing

Version 0.9.0 uses the `balance` endpoint trained for 2,240 GPU updates. It
starts with three specialist networks and updates every parameter of those
networks and the joint output correction. Together they have 7,902,308
trainable parameters. See the [matching training archive](training-source/README.md)
and the [native manifest and file hashes](../balanced/model.json).

## What changed

Two sets of training examples teach different skills. Real passages, blends
and reference-guided assignment teach the separator where an instrument
belongs. Mutes, solos and isolated instruments test what should stay fixed
when another source changes. Their gradients are normalized separately.
When they disagree the intervention term gets more weight. The gain of the
input signal is preserved.

During playback each specialist estimates its own stereo output. In each
of 32 frequency bands the correction compares the estimates and the
residual, using the current block and past observations. No separate deck
signals or future blocks are supplied. The correction and workers maintain
15 recurrent tensors with 30,688 values. Live processing uses the current
128-sample stereo block at 44.1 kHz. The corrected output has 127 samples
of alignment, giving **255 samples (5.782 ms)** including acquisition.

## Waveform quality

Pooled waveform SDR uses the sum of reference energy over all sources and
channels divided by the sum of squared errors, expressed in dB.

| FP32 model | 426 passages | 230 with all four sources | 12 continuous minutes |
| --- | ---: | ---: | ---: |
| Independent v0.7 | 5.027 | 5.285 | 5.059 |
| Starting attention model | 5.426 | 5.738 | 5.383 |
| Balanced | **6.328** | **6.118** | **6.375** |

The matched change to the gradient rule accounts for about 0.08 dB on
the 426 passages. The change from the independent model also includes
joint training, cross-source correction, new training examples and source
assignment supervision. These sets reuse development material. The
230 passages are a subset. Some busy excerpts and solo/mute controls
regressed. No blind listening or independent holdout conclusion follows
from these scores.

## Playback checks

Windows x64 stores selected weight matrices in 16-bit form and performs
arithmetic and recurrent processing in FP32. The portable implementation
uses FP32 weights. The packaged VST3 test compares all four outputs to an
independent CPU PyTorch fixture, checks sample-exact Main and reconstructs
the input across the four stem buses. Dry fallback routes the delayed input
to Main and Other. A 64-sample recovery fade and the linked level envelope
protect the learned outputs. Other therefore carries their net error.

A 128-sample callback has **2.9025 ms** to finish. The callback takes Drums
and starts two helpers on private snapshots for Bass and Vocals. If a
helper is delayed, the callback starts the branch itself and can still
accept a complete current result at a fixed calculation boundary. It never
waits or moves a stem into the next block. A late result from an old
generation cannot enter the stream.

Run `PlaybackCheck <bundle> <fixture> check` for correctness or
`PlaybackCheck <bundle> <fixture> pace 62401` for three minutes of timed
callbacks. The fixture is `balanced/tests/fixtures/balanced-pytorch.bin`
from the repository root. Timing results describe their test host only.
Audio interface and installed DAW performance require separate checks.

For an in-memory test with known stems, use `stream N FRAMES [PASSES]` in
place of `pace 62401`. FRAMES is the number of stereo frames. N is that
length rounded up to whole 128-frame blocks, plus one zero block. Provide
little-endian float32 samples on standard input, first the mix shaped
`[N, 2, 128]`, then the references shaped `[N, 4, 2, 128]` in Drums, Bass,
Vocals, Other order. Zero-pad both arrays. The host reads once before
timing and can play up to ten cycles without resetting the plug-in. It
reports deadlines for each cycle. The pooled waveform score excludes
padding. Repeated cycles test sustained playback on the same material.

## Historical independent model

The remaining notes describe the earlier releases and their legacy build.

The bundled FP32 graph contains independent Drums, Bass and Vocals models,
each using its final 40,000-update parameter EMA. Other is the previous input
hop minus `((Drums + Bass) + Vocals)`. There are no shared learned parameters.

- SHA-256: `0a49388dd2a47986ab9a161c8764c22853b4d601c188ac052eb530f076d513c7`.
- Size: 31,946,241 bytes; self-contained with no external tensor file.
- Input/output: stereo `[1,2,128]` / `[1,4,2,128]` float32 at 44.1 kHz.
- Graph source order: Drums, Bass, Vocals, Other.
- States: five Drums, four Bass and four Vocals, all initially zero.
- Lifecycle: one invalid pre-roll output, previous-hop alignment, one EOF flush.
- Runtime: ORT 1.26.0 CPU, three workers by default in plugin 0.8.0, sequential
  execution and one intra/inter-op thread per session, spinning and KleidiAI
  disabled, preallocated buffers. The parent graph remains bundled for identity
  validation and single-worker diagnostics; parallel playback uses its exact
  three partitions.

`cmake/QualifiedModelContract.cmake` locks the graph identity, geometry and
metadata. Configuration verifies size/hash; loading verifies names, shapes,
types and metadata. Its historical QUALIFIED prefix describes identity checks,
not physical M4 timing certification. The frozen graph's original experimental
schema/key remains unchanged to preserve its verified bytes.

`independent-model.json` records architecture and state shapes;
`independent-checkpoints.json` identifies the three EMA endpoints. The matching
model/training/data/loss/recovery/evaluation/export source is bundled at
`training-source/stemgenrt-0.8.0.tar.gz` with its checksum and source commit,
including the matching partition exporter. The model weights are unchanged.

Independent PyTorch fixtures cover all four stems, reset, alignment and partial
EOF. Full plugin tests cover queue epochs, fallback, offline variable callbacks
and real-time allocation rules. See `release-validation.json` for historical
0.7.0 checks and [parallel-worker evidence](../docs/parallel-workers.md) for the
current runtime. M4 sustained standalone playback passed across 60 measured
minutes per mode, and M1 Pro quick playback passed. Windows Ryzen playback still
had underruns at both tested buffers. The M4 Ableton result is a user report.

Earlier single-worker evidence is retained for comparison:
The returned M4 worker probe missed 7,575 / 105,000 deadlines (7.21%) during its
five-minute released-graph run. A later plugin-path comparison with real-time
synthetic callback and worker observed zero boundary misses across four short
trials and one five-minute trial (145,000 measured callbacks), versus seven with
the same callback and QoS worker. These are different metrics from the earlier
native probe. The newer sustained result concerns the runtime documented above;
independently inspected installed-DAW traces and fresh M4 Pro evidence remain
separate. See [M4 testing](../M4_TESTING.md).
Other can regress because it inherits the net error from the three learned stems.
