# How many images does CBDSL recognition need? (MIS500)

Learning-curve study for Cambodian Sign Language (CBDSL) recognition. MobileNetV2 and
YOLOv8-cls are trained on 10, 25, 50, 100 and 200 images per class (5 seeds each) on a
3-class subset, and tested on familiar signers and one unseen signer.

## 1. Project structure

```
mis500/
├── config.py          all settings (paths, classes, sizes, seeds, epochs)
├── prepare_data.py    scan, quality checks, image properties, splits -> SQLite
├── data_generator.py  dataset class, transforms, seeding
├── network.py         MobileNetV2 and YOLOv8 builders
├── metrics.py         accuracy and confidence-interval helpers
├── train.py           runs sizes x models x seeds, logs to SQLite
├── analyze.py         regression, gains, signer gap, figures
├── requirements.txt
├── run_all.bat        runs the three steps in order (Windows)
├── data/
│   ├── TrainValSample_400/   <class>/<image>.jpg + <image>.json   (training pool)
│   ├── datatestSample1/      <class>/...   (familiar-signer test)
│   └── datatestSample2/      <class>/...   (unseen-signer test)
├── mis500.db          created by prepare_data.py (tables: images, runs, predictions)
└── out/               created by analyze.py (figures and CSV tables)
```

## 2. Requirements

- Python 3.10 to 3.12 (64-bit)
- NVIDIA GPU recommended (developed for an RTX 5070); CPU works but is much slower

## 3. Installation (Windows, PowerShell)

```powershell
cd path\to\mis500
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch first, using the command from https://pytorch.org/get-started/locally/
(select Windows, Pip, Python, and a CUDA build). An RTX 50-series (Blackwell, sm_120)
GPU needs a PyTorch build with CUDA 12.8 or newer. Then:

```powershell
pip install -r requirements.txt
```

Check the GPU is usable:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

`True` must be printed. For an RTX 5070 the architecture list must include `sm_120`.
If it does not, reinstall PyTorch with a newer CUDA build.

## 4. Configure

`config.py` is already set to the 3 study classes (`9_phone`, `20_water`, `3_father`). If `prepare_data.py` reports fewer than 200
training images in the smallest class, the 200 size is skipped automatically.

## 5. Run

```powershell
python prepare_data.py   # ~1 min: checks images, builds splits, creates mis500.db
python train.py          # the long step: all runs, results saved after every run
python analyze.py        # figures and tables in out\
```

or all at once: `run_all.bat`

- `prepare_data.py` prints images per split and class. Check that the counts match your data.
- `train.py` first prints the sizes it will use. Sizes larger than the smallest class count
  are skipped automatically.
- `train.py` can be stopped (Ctrl+C) and restarted; finished runs are not repeated.
- To start over, delete `mis500.db` and run again from `prepare_data.py`.

## 6. Outputs (`out\`)

| File | Content |
|---|---|
| fig1_images_by_class_signer.png | Figure 1: images by class and source |
| fig2_properties_by_signer.png | Figure 2: brightness, blur, box area |
| fig3_learning_curves.png | Figure 3: learning curves with 95% CI bands |
| fig4_signer_gap.png | Figure 4: familiar minus unseen accuracy by size |
| fig5_confusion.png | Figure 5: confusion matrices, smallest and largest size |
| regression.csv | Table: slope on log(n), CI, R², residual normality |
| gains_between_sizes.csv | Gain between consecutive sizes, paired by seed; `flat` = CI includes 0 |
| model_comparison.csv | MobileNetV2 minus YOLOv8, paired by seed |
| powerlaw_fit.csv | Alternative power-law fit on error |
| signer_gap.csv, learning_curve_summary.csv, error_drivers.csv | Supporting tables |

## 7. Method summary

- **Split:** fixed by folder. Training images that are near-duplicates (perceptual hash) of a
  test image are excluded.
- **Subsampling:** for each seed, n images are drawn at random from every class of the training pool.
- **Training:** pretrained ImageNet weights, 20 epochs, no checkpoint selection on test data.
  Augmentation (color jitter, rotation, affine, Gaussian blur) is applied to training images only;
  horizontal flip is excluded.
- **Statistics:** accuracy regressed on log(images per class); 95% t-intervals over 5 seeds.

## 8. Results

Fill in after running `analyze.py`:

| Model | Signer | n=10 | n=25 | n=50 | n=100 | n=200 |
|---|---|---|---|---|---|---|
| MobileNetV2 | familiar | | | | | |
| MobileNetV2 | unseen | | | | | |
| YOLOv8 | familiar | | | | | |
| YOLOv8 | unseen | | | | | |

(Values: mean accuracy from `out\learning_curve_summary.csv`.)

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` is False | Reinstall PyTorch with a CUDA 12.8+ build |
| `WARNING: missing folder ...` | Class name in `CLASSES` does not match the folder name |
| Some sizes skipped | Fewer images per class than the size; edit `SIZES` in `config.py` |
| YOLO weights download fails | Download `yolov8n-cls.pt` manually into the project folder |
| Out of GPU memory | Lower `BATCH` in `config.py` |
