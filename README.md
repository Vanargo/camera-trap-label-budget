# Camera Trap Label Budget

[Описание и результаты на русском](README.ru.md)

When a camera-trap model moves to a new camera, which image sequences should someone label first? This study gives uncertainty sampling and random sampling the same budget of 20 labels from the first 40 sequences. It then measures how many animal-containing sequences each approach misses when people can review only part of the later sequences.

## Result on held-out cameras

Across 15 held-out cameras, uncertainty sampling missed **67.46%** of animal-containing sequences at the primary review budget of 25%. Random sampling missed **66.77%**, a difference of **0.69 percentage points** in its favor. The two approaches tied on 11 cameras, and each missed fewer sequences on two. The random result on each camera is the average of ten draws. [Held-out scores and counts](reports/held-out-evaluation-v01.json)

![Paired differences in missed animal sequences on 15 cameras at 25% review. Uncertainty sampling missed fewer on 2 cameras, tied on 11, and missed more on 2.](figures/held-out-camera-differences.png)

| Share of later sequences reviewed | Uncertainty sampling | Random sampling | Without adaptation | Lowest possible miss rate |
|---|---:|---:|---:|---:|
| **25%** | **67.46%** | **66.77%** | **67.42%** | **55.00%** |
| 50% | 35.71% | 35.37% | 36.64% | 32.27% |

Rates give each camera equal weight. The 25% budget was selected using 10 development cameras before the held-out comparison. The evaluation covers 5,318 later sequences, including 2,870 with animals according to archive labels. The lowest possible rate accounts for cameras where the review budget cannot cover all animal-containing sequences. The result applies to this dataset, model, and review policy. Review effort is measured by the number of sequences. [Study protocol](research/pilot_protocol.md) · [Budget selection](research/review_budget_sensitivity.md) · [Full results](research/held_out_results.md)

## Verify the reported numbers

With Python 3.12, run this from the repository root. The script recalculates the reported rates and ranking scores using the saved predictions and labels. It uses only Python's standard library.

```text
python -B scripts/verify_held_out_report.py reports/held-out-evaluation-v01.json
```

Expected output begins with `Verified 15 cameras`. See the [evidence and attribution notes](reports/README.md) for what each report contains.

## Repeat the experiment on Windows

Use 64-bit Python 3.12 and PowerShell. The labeled iWildCam archive download is approximately 12 GB. The downloader keeps completed parts so an interrupted download can resume, and checks the complete archive against the published checksum. Allow about 24 GB for the assembled archive and its retained parts. The evaluation runs on a CPU.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r research/pilot_requirements.txt
.\.venv\Scripts\python.exe -B scripts/fetch_iwildcam.py data/iwildcam
Invoke-WebRequest -UseBasicParsing -Uri https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth -OutFile data/iwildcam/mobilenet_v3_small-047dcff4.pth
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B scripts/run_held_out_evaluation.py --archive data/iwildcam/iwildcam_v2.0.tar.gz --weights data/iwildcam/mobilenet_v3_small-047dcff4.pth --output reports/held-out-evaluation-repeat.json
python -B scripts/verify_held_out_report.py reports/held-out-evaluation-repeat.json
```

The runner checks the input files and reproduces the development results at 25% and 50% before scoring the held-out cameras. It writes results to a new file, preserving the original evidence. Use a fresh output filename on subsequent runs.

## Data and development credits

The experiment uses the [iWildCam 2020 dataset](https://arxiv.org/abs/2004.10340) as distributed in [iWildCam-WILDS 2.0](https://wilds.stanford.edu/datasets/#iwildcam) and the [TorchVision MobileNetV3-Small weights](https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.mobilenet_v3_small.html). The source images and pretrained weights are downloaded separately. [Data attribution and usage terms](reports/README.md)

ChatGPT assisted with the protocol, implementation, and tests. The saved scores can be checked with a separate calculation that uses exact fractions and groups tied scores. [Independent verifier](scripts/verify_held_out_report.py) · [Known-answer tests](tests/test_held_out_evaluation.py)

## License

The original Python code in `scripts/` and `tests/` is available under the [MIT License](LICENSE). The iWildCam-WILDS data and report data retain the terms described in the [data attribution notes](reports/README.md).
