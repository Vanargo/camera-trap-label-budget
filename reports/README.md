# Evidence and data attribution

The four JSON files preserve the original outputs of the study. They contain selected or derived records from iWildCam-WILDS v2 and project-generated calculations. The source of the camera-trap data is the Wildlife Conservation Society, via the iWildCam competition dataset and the WILDS benchmark. The labeled archive was obtained from the WILDS authors' mirror at revision `78b5e7d858adb01cb5661c7b5f8666a4e91be2cb`. Its SHA-256 is `05c872f46eee44315f79bc90f4098c69ae3799a2b95116db02292ea1b4e370d2`. [iWildCam dataset paper](https://arxiv.org/abs/2004.10340) · [WILDS benchmark paper](https://proceedings.mlr.press/v139/koh21a.html) · [Archive mirror](https://huggingface.co/datasets/pangwei/wilds-iwildcam/tree/main)

The iWildCam-WILDS input data are distributed under the **Community Data License Agreement – Permissive – Version 1.0**. Each report has an adjacent `.license` notice describing the transformations and linking to the agreement. The notices sit beside the JSON so the original report checksums still identify the exact files used between study stages. [WILDS dataset terms](https://wilds.stanford.edu/datasets/#iwildcam) · [Full agreement](https://spdx.org/licenses/CDLA-Permissive-1.0.html)

| Report | Contents |
|---|---|
| [Data audit](iwildcam-data-audit.json) | Camera identifiers, time bounds, counts, and eligibility for the early and late split. |
| [Development pilot](label-budget-pilot-v01.json) | Selected sequence identifiers, miss counts, and summaries at 50% review. |
| [Budget sensitivity](review-budget-sensitivity-v01.json) | Camera-level counts and the selection of the primary review budget. |
| [Held-out evaluation](held-out-evaluation-v01.json) | Selected sequence identifiers, derived binary animal-presence labels, model scores, miss counts, and ranking scores. |

## Recreate the figure

With Matplotlib 3.10.8 installed in a separate Python environment, run from the project root.

```text
python -B scripts/plot_held_out_differences.py reports/held-out-evaluation-v01.json figures/held-out-camera-differences.png
```
