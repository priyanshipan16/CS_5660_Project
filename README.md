# CS 5660 — Shape Reconstruction and Composition

California State University, Los Angeles

## Project overview

This project explores whether simple geometric shapes can be automatically arranged into recognizable objects. It combines computer vision, image composition, CLIP-based recognizability scoring and search algorithms.

The workflow consists of:

1. **Dataset preparation:** Generate synthetic shapes and organize real-world images into shape kits.
2. **Shape extraction:** Segment, classify and extract geometric properties and transparent cutouts.
3. **Composition:** Arrange shapes using position, rotation, scale and layer ordering.
4. **Evaluation and optimization:** Score compositions using CLIP and compare random search with a genetic algorithm.

## Software requirements

- Python 3.13 (validated extraction environment), pip and Git.
- NumPy, pandas, Pillow, OpenCV and Matplotlib.
- PyTorch, torchvision and OpenCLIP (`open_clip_torch`).
- Google Colab or JupyterLab.
- Internet access for repository cloning and pretrained model downloads.
- CPU supported; a CUDA-capable GPU is recommended for longer optimization runs.

Pinned extraction dependencies are available in [requirements.txt](extraction_v1_1/requirements.txt).

## Running the project

### Option 1: Google Colab (recommended)

1. Open [CS_5660_FinalProject.ipynb in Google Colab](https://colab.research.google.com/github/priyanshipan16/CS_5660_Project/blob/main/CS_5660_FinalProject.ipynb).
2. Connect to a Python runtime. Select a GPU under **Runtime → Change runtime type** if available.
3. Run the notebook from top to bottom using **Runtime → Run all**.
4. Review the generated shape masks, cutouts, evaluation tables and compositions.
5. The extended Version 1.1 section evaluates all 30 real-world images. The subsequent CLIP, Random Baseline and Genetic Algorithm sections generate and score compositions.

The notebook automatically sets up the repository in temporary workspaces. The historical sections use the frozen checkpoint, while Version 1.1 uses `main`. Download generated outputs before ending the session.

### Option 2: Local execution

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/priyanshipan16/CS_5660_Project.git
cd CS_5660_Project
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies and start JupyterLab:

```bash
python -m pip install -r extraction_v1_1/requirements.txt
python -m pip install matplotlib jupyterlab torch torchvision open_clip_torch
jupyter lab
```

Open `CS_5660_FinalProject.ipynb` and run the cells sequentially. The notebook serves as the interactive interface.

### Optional standalone extraction

Evaluate the 30-image dataset or assemble the expanded shape assets:

```bash
python extraction_v1_1/evaluate.py
python extraction_v1_1/setup_assets.py
```

The setup utility creates `data_v1_1/` without overwriting the original assets. It must be run only if that directory does not already exist.

## Dataset and results

The project uses 120 synthetic shapes and 30 real-world development images across five geometric shape categories.

| Extraction method | Extraction rate | Classification accuracy |
|---|---:|---:|
| Baseline | 46.67% | 46.67% |
| Version 1.0 | 70.00% | 70.00% |
| Version 1.1 | 90.00% | 83.33% |

Results above are measured on the same 30-image development dataset, not an independent test set. The notebook also displays composition images, CLIP scores and optimization results. For a quick composition demo, keep the default single seed and 200 evaluations; for longer experiments, use the defined full seed list and evaluation budget.

## Repository structure

```text
CS_5660_Project/
├── CS_5660_FinalProject.ipynb  # Complete project notebook
├── data/                      # Images, metadata, cutouts and kits
├── outputs/                   # Evaluation and composition outputs
├── extraction_v1_1/           # Extended extraction and evaluation
└── README.md
```

See [Version 1.1 documentation](extraction_v1_1/README.md) for detailed extraction results and reproducibility information. Exact results can vary across software environments.
