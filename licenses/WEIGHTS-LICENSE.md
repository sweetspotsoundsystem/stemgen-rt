# Model weights and training data

The repository's MIT licence covers its original software. It is not a grant of
rights in training recordings, nor a clearance for commercial use of weights.

## Balanced in 0.9.0

Axel Delafosse / StemgenRT licenses the Balanced model weights under
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-nc-sa/4.0/).
This covers the FP32 ONNX graph, the native parameters in the AU and VST3
bundles and the native download. The software has its own license.

When sharing these weights, credit Axel Delafosse / StemgenRT, link to the
[original model](https://github.com/sweetspotsoundsystem/StemgenRT-5.8/releases/tag/v0.9.0)
and the license, retain the notices and indicate changes. Use the weights
for noncommercial purposes. If you share adapted weights, apply the same
license. See the [full license text](CC-BY-NC-SA-4.0.txt).

The final training stage used MUSDB18-HQ, MoisesDB and 32 additional
commercial recordings. Dataset credits include Z. Rafii et al.,
[MUSDB18-HQ](https://zenodo.org/records/3338373) (2019), and I. Pereira,
F. Araújo, F. Korzeniowski and R. Vogl,
[MoisesDB](https://arxiv.org/abs/2307.15913) (2023).
The recordings are excluded from the release. This license covers the
publisher’s rights in the weights. It grants no rights in the recordings.

## Earlier independent weights

For new distributions of the v0.7 independent weights (also used by software
0.8.0), the publisher licenses its rights in those weights under
[CC BY-NC-SA 4.0](CC-BY-NC-SA-4.0.txt). Credit Axel Delafosse / StemgenRT
and the dataset creators listed in [MODEL_CARD.md](https://github.com/sweetspotsoundsystem/StemgenRT-5.8/blob/main/MODEL_CARD.md), identify
changes, retain this notice, and observe the non-commercial and share-alike terms.
This grant covers only rights the publisher can grant. It does not resolve the
application of dataset terms to trained weights or authorize restricted uses of
the underlying music. No commercial clearance is represented.

Training used MUSDB18-HQ, whose dataset terms restrict commercial use, and
MoisesDB, distributed under CC BY-NC-SA 4.0. Confirm the applicable permissions
before commercial deployment or redistribution. A new weights notice cannot
revoke any valid rights already granted to earlier recipients, or cure missing
third-party permissions.

The legacy v0.6.x models have a different lineage, including additional
third-party audio with incompletely documented provenance and pseudo-labels.
This notice does not relicense or clear those artifacts. The v0.6.x plugin release
attachments and the model downloader's v0.6.2 link have been withdrawn pending
provenance and rights review. Historical baseline descriptions, checksums and
local compatibility remain. This withdrawal does not erase Git/LFS history,
existing copies or third-party mirrors, and does not revoke valid prior grants.
The v0.7 independent models were trained from scratch without that
additional audio or teacher initialization.
