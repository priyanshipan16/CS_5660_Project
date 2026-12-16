# CS 5660 — Shape Reconstruction and Composition

California State University, Los Angeles | Academic group project

## Project overview

Can a search algorithm arrange simple geometric shapes into a recognizable object? This project builds a pipeline for preparing synthetic and real-world images, extracting and classifying shapes, creating transparent cutouts, rendering compositions, and searching for recognizable layouts using CLIP.

| Stage | Implementation |
|---|---|
| Phase 1 | Synthetic dataset generation, development/test splits, image preparation and shape kits |
| Phase 2 | Foreground segmentation, geometric properties, shape classification, cutouts and evaluation |
| Version 1.1 extension | Evaluation of all 30 contributed images, additional extraction fallbacks and optional expanded composition assets |
| Phase 3 | Composition renderer, CLIP recognizability scoring, random search baseline and genetic algorithm |

The original Version 1.0 experiments are preserved. Version 1.1 is integrated into the shared notebook without replacing the original Phase 3 inputs or changing the original classifier.

## Software requirements

**Recommended:** Google Colab in a web browser. No local installation is required when using its managed runtime, other than installing any missing Python packages in the notebook.

For local execution:

- Python 3.13 (used in the recorded validation environment), with pip and a virtual environment.
- Git and an internet connection to clone the repository and download the pretrained model.
- JupyterLab or Jupyter Notebook to interact with the shared notebook.
- A CPU is sufficient for image extraction and small composition experiments. A CUDA-capable GPU with a compatible PyTorch installation is recommended for longer CLIP-driven searches.
- Local disk space for the repository, generated assets and the CLIP model weights (the recorded model download was approximately 605 MB).

### Python dependencies

| Package | Purpose |
|---|---|
| NumPy | Image arrays and numerical operations |
| pandas | Dataset metadata, evaluation tables and CSV reports |
| Pillow | Image loading, resizing, transparent cutouts and rendering |
| OpenCV (opencv-python) | Segmentation, contours, GrabCut and geometric analysis |
| Matplotlib | Dataset and result visualization |
| PyTorch and torchvision | Neural network inference and image transforms |
| open_clip_torch | CLIP model and tokenizer |
| IPython / JupyterLab | Interactive notebook and image display |

The validated standalone extraction environment is pinned in [extraction_v1_1/requirements.txt](extraction_v1_1/requirements.txt): NumPy 2.4.6, pandas 2.2.3, Pillow 13.0.0 and opencv-python 5.1.0.95. The shared notebook installs OpenCLIP in its initial setup cell. Exact floating-point reproduction may depend on Python, the library versions and the platform.

## Option A — Run the complete project in Google Colab (recommended)

1. Open [CS_5660_FinalProject.ipynb in Google Colab](https://colab.research.google.com/github/priyanshipan16/CS_5660_Project/blob/main/CS_5660_FinalProject.ipynb). Make sure you are opening the notebook from the **main** branch.
2. Sign in to Colab if necessary and connect to a Python runtime. For Phase 3, select a GPU runtime from **Runtime → Change runtime type** if one is available. CPU mode also works for a quick test.
3. Start with a fresh runtime. Run the initial installation and project setup cells. The notebook installs `open_clip_torch` and clones the frozen `phase2-checkpoint` branch into a temporary directory for historical experiments.
4. Run the notebook from top to bottom using **Runtime → Run all**, or use the play button beside each code cell in sequence. If a cell fails, resolve the message before running dependent cells.
5. Review the historical dataset, extraction, classification and house composition sections. Their 12-image results are intentionally preserved.
6. Run the **Extended Project — Version 1.1** section. Its setup automatically uses the current `main` repository in a separate workspace if needed. It evaluates all 30 contributed images, displays the performance comparison and builds `data_v1_1/` when it does not already exist. Leave `V11_REPO_BRANCH` set to `main`.
7. Run **CLIP recognizability scorer**, **Random Baseline** and **Genetic Algorithm** in order. The first model initialization downloads the pretrained weights. The notebook displays the best composition and its recognizability score for each search.
8. Download any generated files you wish to retain before disconnecting the runtime. Temporary Colab files are not automatically committed to GitHub.

For the shortest demonstration, use the default Phase 3 settings (`KIT_ID = "development_01"`, `RUN_SEEDS = [0]`, `RUN_BUDGET = 200`). For the intended longer experiment, use `RUN_SEEDS = SEEDS` (seven seeds, 0–6) and `RUN_BUDGET = BUDGET` (2,000 evaluations per seed, per search algorithm). Keep the seed and budget identical for both methods when comparing results.

There is no separate graphical desktop or web application to launch. The notebook is the interactive interface.

## Option B — Set up and run locally

### 1. Clone the repository

From a terminal (PowerShell on Windows or a terminal on macOS/Linux):

```bash
git clone https://github.com/priyanshipan16/CS_5660_Project.git
cd CS_5660_Project
python -m venv .venv
```

Activate the environment:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### 2. Install dependencies

From the repository root, in the activated environment:

```bash
python -m pip install --upgrade pip
python -m pip install -r extraction_v1_1/requirements.txt
python -m pip install matplotlib jupyterlab torch torchvision open_clip_torch
```

For GPU execution, install a PyTorch build compatible with your GPU and drivers. If you only need the standalone extraction evaluation, the requirements file alone is sufficient; the CLIP and notebook packages are not needed.

### 3. Start the notebook

```bash
jupyter lab
```

Open `CS_5660_FinalProject.ipynb` in the browser, select the activated Python kernel and run the cells in sequence as described in Option A. The notebook creates a temporary historical workspace rather than modifying your clone. Its Version 1.1 setup can use an existing repository root or clone a separate copy.

### 4. Run the standalone 30-image extraction evaluation (optional)

This command reproduces Version 1.1 extraction and classification without running CLIP or the composition searches:

```bash
python extraction_v1_1/evaluate.py
```

To save a new CSV, supply a path that does not already exist:

```bash
python extraction_v1_1/evaluate.py --output evaluation_v1_1.csv
```

The expected reference results are 30 images, 27 successful extractions, 25 correct classifications and zero execution errors, followed by `Recorded-result reproduction: PASS` in the validated environment. The script compares results to the committed report before saving a CSV.

### 5. Prepare optional expanded assets

```bash
python extraction_v1_1/setup_assets.py
```

This creates `data_v1_1/` with 147 extracted shape records and 30 compatible kits (25 original kits and five new real-image kits). It refuses to overwrite an existing directory. The original `data/` directory remains unchanged. This step is not required for the standard Phase 3 demo.

The existing renderer can load expanded assets using, for example, `load_kit_cutouts(V11_DATA_DIR, "real_v1_1_development_01")` after the relevant notebook sections have run. The default Phase 3 notebook experiment intentionally uses the original `data/` directory; expanded-kit optimization is optional, not a replacement for the historical experiments.

## Expected results

The real-image development dataset contains **30 images** (six from each of the five team members). The following comparison uses those same 30 images for all methods.

| Algorithm | Successfully extracted | Correctly classified | Extraction rate | Classification accuracy |
|---|---:|---:|---:|---:|
| Baseline | 14/30 | 14/30 | 46.67% | 46.67% |
| Version 1.0 | 21/30 | 21/30 | 70.00% | 70.00% |
| Version 1.1 | 27/30 | 25/30 | 90.00% | 83.33% |

Version 1.1 adds LAB color segmentation, edge-based extraction and dark-object thresholding as fallbacks. It preserves successful Version 1.0 evaluations. Three images remain unextracted, two extracted squares are misclassified as rectangles, and one correctly classified polygon was excluded from the approved composition pool after visual review. All 30 images are development data, not an independent test set.

## Repository structure and outputs

```text
CS_5660_Project/
├── CS_5660_FinalProject.ipynb     # Shared project notebook
├── README.md                   # This guide
├── data/
│   ├── real_raw/                # 30 contributed source images on main
│   ├── real_processed/          # Original processed assets
│   ├── real_metadata.csv        # Historical 12-image metadata
│   ├── extracted_shapes.json   # Original unified shape records
│   └── kits/                   # Original composition kits
├── outputs/
│   ├── phase2_evaluation/      # Historical evaluation reports
│   └── compositions/           # House composition PNG and JSON
└── extraction_v1_1/
    ├── extraction_v1_1.py      # Standalone extraction algorithm
    ├── evaluate.py             # 30-image evaluation
    ├── setup_assets.py         # Optional expanded-asset setup
    ├── requirements.txt        # Pinned extraction dependencies
    ├── metadata/               # Expanded ground truth and shape metadata
    ├── masks/                  # Additional binary masks
    ├── cutouts/                # Additional transparent RGBA cutouts
    ├── kits/                   # Five optional new composition kits
    └── reports/                # Evaluation and compatibility CSVs
```

In a notebook session, original generated artifacts are under `PROJECT_DIR / "data"` and `PROJECT_DIR / "outputs"`. The extended repository is identified by `V11_PROJECT_DIR`; its reports are in `extraction_v1_1/reports/` and optional assembled assets in `data_v1_1/`.

Key committed references:

- [Version 1.1 performance comparison](extraction_v1_1/reports/version_1_1/performance_comparison.csv)
- [30-image evaluation results](extraction_v1_1/reports/version_1_1/real_final.csv)
- [Standalone reproducibility report](extraction_v1_1/reports/version_1_1/standalone_reproducibility.csv)
- [Version 1.1 technical documentation](extraction_v1_1/README.md)

## Reproducibility and troubleshooting

Historical Phase 2 validation reproduced all six required files, matched all four numerical evaluation reports, loaded all 25 original kits and reproduced the house demonstration. Version 1.1 validation reproduced all 30 standalone evaluation records in its validation runtime; all 30 original and new kits loaded, 25 original compositions rendered identically in the expanded directory, and 500 renderer stress-test layouts succeeded. The original CLIP concepts and scores also matched in the compatibility test. These checks do not establish identical end-to-end optimizer results across every environment.

- **Missing Python module:** install the listed dependencies in the active notebook kernel/virtual environment. Restart the kernel if package installation changes an already-loaded dependency.
- **Only 12 images in historical results:** this is expected. Run the Version 1.1 section or `evaluate.py` for the full 30-image evaluation.
- **`Recorded-result reproduction` assertion fails:** check Python and the pinned extraction dependencies, as numerical results may differ across versions. In Colab, the extraction pins can be installed in a fresh runtime using `%pip install numpy==2.4.6 pandas==2.2.3 Pillow==13.0.0 opencv-python==5.1.0.95` before running the notebook. If a pinned wheel is unavailable for that runtime, use a compatible Python environment rather than changing the stored reference results.
- **`data_v1_1/` already exists:** reuse the previously generated directory or use a fresh clone to rebuild; the setup utility will not overwrite it.
- **CLIP takes a long time:** use a GPU runtime if available and start with the default quick-test budget. Internet access is required for the first model download.
- **Kernel or runtime disconnects:** reconnect and rerun the setup and prerequisites. Download temporary artifacts before the session ends.

## Contributors and collaboration

Team members: Priyanshi Panchal, Luis Badillo, Jesus, Alex and Mirza Kazim Ali Khan.

Priyanshi contributed algorithm improvements, 30-image evaluation, reproducibility validation and notebook integration. Luis contributed the composition renderer and original house demonstration. All five contributed real-world images. The team developed the composition, CLIP scoring and optimization pipeline collaboratively.

Preserve validated algorithms and historical assets, use separate branches for new development, coordinate changes to teammates' work and validate changes before merging into `main`.
