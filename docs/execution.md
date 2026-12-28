# Running DEAR-UAV

Use the repository root as the working directory. Paths below assume a local `data/` directory and write to `work/`. Symlinks to local storage are fine. Use a separate working directory for each independent reproduction. The commands target Linux with a CUDA GPU.

## 1. Environment

The original server ran Python 3.9.25, PyTorch 2.1.2+cu121, torchvision 0.16.2+cu121 and Ultralytics 8.3.161 on Tesla P40 GPUs. Python 3.9 is a legacy environment. Use an isolated environment and load only trusted local weights. The direct dependency pins include reconstruction choices for Pillow and OpenCV. Record the resolved dependencies with each run.

```bash
conda create -n dear-uav python=3.9.25 pip -y
conda activate dear-uav
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export USE_TF=0 YOLO_AUTOINSTALL=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work weights logs
python -m pip freeze > work/environment.txt
git rev-parse HEAD > work/revision.txt
python -c 'import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, ultralytics.__version__, torch.cuda.get_device_name(0))'
python -m unittest discover -s tests -v
```

Expect all ten tests to run with the full dependencies. Tests use generated fixtures and the numerical records. They do not download checkpoints.

## 2. Data and initial weights

Obtain the **DET** train, val and labeled test-dev archives from the [VisDrone dataset project](https://github.com/VisDrone/VisDrone-Dataset). Extract each archive without changing filenames. Keep test-dev separate until step 6. Do not substitute test-challenge. The expected layout is

```text
data/VisDrone2019-DET-train/images/*.jpg
data/VisDrone2019-DET-train/annotations/*.txt
data/VisDrone2019-DET-val/images/*.jpg
data/VisDrone2019-DET-val/annotations/*.txt
data/VisDrone2019-DET-test-dev/images/*.jpg
data/VisDrone2019-DET-test-dev/annotations/*.txt
weights/yolov8s.pt
weights/rtdetr-l.pt
```

Obtain the pretrained COCO weights from [Ultralytics assets](https://github.com/ultralytics/assets/releases). RT-DETR-L is optional for the primary experiment. These are initial detector weights. The restoration objective uses a detector fine-tuned on VisDrone.

```bash
python -m dear_uav.prepare
python -m dear_uav.detector --pretrained weights/yolov8s.pt
```

Expected inventory is 6,471 train images with 343,202 targets and 548 validation images with 38,759 targets. Preparation writes split JSON files and `work/cohorts.json`. Detector fitting copies images and writes normalized labels under `work/detector/`. It uses the full train and validation splits. It stops if a run already exists.

To reuse a trusted frozen VisDrone detector, skip the detector command and put the trained file at `work/detector/run/weights/best.pt`. The original YOLOv8s SHA256 was `d02fe527d3b8ce0bfb92f235e32317ad5e967d32c1673cd0cdedcad652f87bfd`. Independent retraining can produce a different hash.

## 3. Generate paired inputs

```bash
python -u -m dear_uav.weather train
python -u -m dear_uav.weather val
```

The first run retrieves [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) at the revision in `weather.py` and verifies its weight digest. Keep the cache to run offline with `HF_HUB_OFFLINE=1`. Expect 8,640 train PNGs and 1,362 validation PNGs. Only level 3 is saved for evaluation. Generation resumes by source and verifies all files before writing its manifest.

## 4. Train the long schedule

```bash
bash scripts/fit.sh 960
for seed in 42 123 456; do
    python -u -m dear_uav.train --seed "$seed" --aod || break
done
```

The first command fits three teachers and four independent descendants per teacher. The second fits three AOD baselines. Expect 18 checkpoints and 18 completion markers under `work/n960/`. Repeating the same training command resumes the most recent saved update. A change in the bound configuration requires a fresh run. Avoid concurrent writes to the same checkpoint.

To reproduce the matched 96-image control, run `bash scripts/fit.sh 96`. On two GPUs the following is an alternative to the first command above. Run the AOD loop separately afterward.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/fit.sh 96 & small=$!
CUDA_VISIBLE_DEVICES=1 bash scripts/fit.sh 960 & large=$!
wait "$small" && wait "$large"
```

## 5. Validation

```bash
python -u -m dear_uav.predict val --include-aod
python -u -m dear_uav.score work/n960/val-aod --out work/score-val --workers 4
```

For the optional small control use `python -m dear_uav.predict val --size 96` followed by `python -m dear_uav.score work/n96/val --out work/score-val96 --workers 4`. Each score run writes to a **new** directory. Results include `summary.csv`, per-class `metrics.csv`, `events.npz`, `counts.csv`, paired draws, 18 bootstrap arrays, `primary_delta.npy` and a checksum manifest.

## 6. Held-out test-dev

Finalize the models and analysis choices before opening test-dev. Keep the same checkpoints for all four conditions.

```bash
python -m dear_uav.prepare --test-dev
python -u -m dear_uav.weather test-dev
python -u -m dear_uav.predict test-dev --include-aod
python -u -m dear_uav.score work/n960/test-dev-aod --out work/score-test --workers 4
python -m dear_uav.audit work/score-test
```

Expect 1,610 distinct sources, 75,102 targets, 50,816 small objects, 4,830 generated PNGs and 1,610 prediction archives. Each source has 4 conditions × 19 configurations, giving 122,360 inference inputs. A completed prediction can be reused on restart if its checksum matches. The original test run directory used about 11 GiB, separate from training inputs and detector files.

Scoring is CPU intensive. It holds matching statistics in RAM. Use `--workers 1` for serial scoring. Multiple workers use Linux fork and share read-only statistics. The default is 3,000 resamples. Use a fresh output with `--resamples 5` for a pipeline check only. The reconstruction defaults to seed 42. For the identical source draws use `--draws` with the matching original file and the original sorted source order.

## 7. Reuse existing results

If you have the original experiment directory, run the following from this clone with the environment active. Set `STUDY` to your local path. The audit needs only NumPy. It verifies saved checksums, recomputes the primary difference from AP and recombines the bootstrap arrays and event counts without rerunning the detector.

```bash
export STUDY=/path/to/DEAR-UAV-independent
SCORE="$STUDY/artifacts/phase8/score8d4_4vivg2aw"
python -m dear_uav.audit "$SCORE"
```

For a deeper check, rerun the full evaluator using the original prediction archives, original draws and the pinned training environment. This command writes a separate result directory.

```bash
python -u -m dear_uav.score "$STUDY/artifacts/phase8/test_run_v1" \
    --draws "$SCORE/draws.npy" --workers 4 --out work/score-replay
python -m dear_uav.audit work/score-replay
```

## 8. Secondary experiments

```bash
python -m dear_uav.detector --rt --pretrained weights/rtdetr-l.pt
python -m dear_uav.transfer
python -m dear_uav.benchmark --rt
```

The transfer command uses the 454 validation images, a clean-trained RT-DETR-L checkpoint and the six n960 uniform and DEAR restorers. It writes `work/transfer.csv`. To reuse the original RT detector, pass `--rt /path/to/best.pt --settings /path/to/clean_metrics.json` to `transfer`. The settings file restores the original validator options. Otherwise the reconstructed defaults use image size 800, batch 2, confidence 0.001 and a maximum of 600 detections. Keep one GPU visible.

Omit `--rt` from the benchmark to time only DEAR and YOLO. The benchmark expects weights in the default directories. It measures forward passes on one resident FP32 input, with 30 warm-ups and three rounds of 100 iterations. It excludes I/O, transfers and postprocessing. Timing depends on hardware and load.
