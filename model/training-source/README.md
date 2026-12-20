# Matched training source

The default plug-in ships with `stemgenrt-0.9.0.tar.gz`. Extract the archive
and read `docs/balanced.md` and `docs/training.md`. It contains the
specialists, cross-source attention, objectives, data pipeline, optimizer and
moving-average recovery, evaluation, and both native and ONNX export.
The exact public commit, tree, build tools and archive digest are in
`sha256.json`. Run `python scripts/verify-training-source.py` from the
plug-in root to check them against the runtime and waveform fixtures.

The source distributions exclude training recordings, weights, checkpoints
and private run logs. The earlier 0.8.0 archive and `sha256-v0.8.0.json`
support the historical independent model.
