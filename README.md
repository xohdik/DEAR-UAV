# DEAR-UAV

**Detection-evidence-aware restoration for UAV object detection in adverse weather**

DEAR-UAV learns a gated RGB correction with 13,060 parameters. During training a frozen detector compares the clean, degraded and restored views of each annotated object. At inference the restorer needs only the input image. The weather label controls the training loss.

This repository provides a portable reconstruction of the main three-seed experiment from the research scripts. It includes the matched training schedules, adapted AOD baseline, YOLOv8s evaluation, RT-DETR-L validation transfer, timing and paired source bootstrap. The [execution guide](docs/execution.md) describes a full run and routes for reusing saved artifacts. The [protocol](docs/protocol.md) defines the controls, metrics and limits of reproduction.

## Start here

Run these commands from a Linux shell. The quick check uses a CPU and the included numerical tables. No dataset or model downloads are needed for this check.

```bash
git clone https://github.com/xohdik/DEAR-UAV.git
cd DEAR-UAV
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==1.26.4 Pillow==10.4.0
python -m dear_uav.summary
python -m unittest discover -s tests -v
```

Use Python 3.9–3.12 for this quick check. Three model tests skip when PyTorch is absent. For training, start with the [full environment](docs/execution.md#1-environment).

The summary recomputes the weather means, checks contrasts against the per-seed values and bootstraps 454 paired validation records. It reads the reported test-dev interval from the table. Recomputing that interval takes either [the 18 original bootstrap arrays](docs/execution.md#7-reuse-existing-results) or a full scoring run.

## Reference results

VisDrone2019-DET test-dev, 1,610 source images, three synthetic degradations, YOLOv8s fixed across three restoration seeds. Entries are mAP50–95 in percent. The weather mean gives equal weight to rain, fog and low light.

| Processing | Clean | Rain | Fog | Low light | Weather mean |
|---|---:|---:|---:|---:|---:|
| Untreated | 20.5644 | 17.5285 | 14.4377 | 17.0702 | 16.3455 |
| AOD adapted | 16.1088 | 13.5020 | 17.0600 | 15.7042 | 15.4221 |
| Teacher | 19.7468 | 17.2505 | 16.0353 | 17.1953 | 16.8271 |
| Base | 19.1552 | 16.7790 | 16.7393 | 17.2678 | 16.9287 |
| Fixed | 20.1163 | 17.5568 | 16.0569 | 17.3367 | 16.9835 |
| Uniform | 19.9182 | 17.3912 | 16.3126 | 17.3320 | 17.0119 |
| DEAR-UAV (`skip_fog`) | 19.9474 | 17.3896 | 16.3257 | 17.3475 | 17.0209 |

The improvement over untreated input was **0.675436 percentage points**. The contribution of the conditional schedule relative to the uniform control was much smaller, **+0.009002 points** (paired 95% interval **[+0.000808, +0.021371]**). The difference reversed on validation with YOLOv8s (−0.006476 points) and RT-DETR-L (−0.033288 points). Clean and rainy test-dev accuracy fell relative to untreated input. These results concern synthetic conditions and do not establish a general advantage on real weather.

## Repository map

| Location | Purpose |
|---|---|
| [prepare.py](dear_uav/prepare.py), [weather.py](dear_uav/weather.py) | Index official annotations, exclude overlaps and generate paired RGB variants |
| [models.py](dear_uav/models.py), [loss.py](dear_uav/loss.py) | Gated restorer, adapted AOD and detection objectives |
| [detector.py](dear_uav/detector.py), [train.py](dear_uav/train.py) | Detector fitting and resumable restoration training |
| [predict.py](dear_uav/predict.py), [score.py](dear_uav/score.py) | Prediction archives, per-class AP, paired events and intervals |
| [transfer.py](dear_uav/transfer.py), [benchmark.py](dear_uav/benchmark.py) | Cross-detector validation and CUDA forward timing |
| [results](results/), [tests](tests/) | Reference summaries, anonymized paired counts and checks |

Raw VisDrone files, predictions and trained weights are external inputs or generated artifacts. Obtain them under their applicable terms. Use only trusted checkpoints. The aggregate tables are from the original study. They are not outputs of a fresh training run of this refactor.
