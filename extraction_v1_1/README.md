# Real-World Shape Extraction — Version 1.1

## CS 5660 Shape Reconstruction Project

### Overview

This package extends the original Phase 1 and Phase 2
real-world shape extraction pipeline from 12 contributed
images to 30 images.

It is an optional extension. The existing shared notebook,
original datasets, composition kits and Phase 3
implementations remain unchanged.

### Methodology

The original Version 1.0 extraction and classification
functions are preserved.

When the original extraction fails, Version 1.1 attempts:

1. LAB color-distance segmentation.
2. Edge-based extraction.
3. Dark-object segmentation using Otsu thresholding.

Candidate masks are evaluated using geometric quality
criteria, including solidity, extent, foreground area
and image-border contact.

The original shape classifier remains unchanged.

### Evaluation Results

All algorithms were evaluated on the same 30 contributed
development images.

| Algorithm | Extracted | Correct | Extraction | Accuracy |
|-----------|-----------|---------|------------|----------|
| Baseline | 14/30 | 14/30 | 46.67% | 46.67% |
| Version 1.0 | 21/30 | 21/30 | 70.00% | 70.00% |
| Version 1.1 | 27/30 | 25/30 | 90.00% | 83.33% |

Compared with Version 1.0, Version 1.1 improves extraction
success by 20 percentage points and classification accuracy
by 13.33 percentage points.

### Additional Assets

- 15 additional binary masks.
- 15 additional transparent RGBA cutouts.
- 30-image contributed dataset metadata.
- 24 approved contributed shapes in the expanded shape pool.
- Five optional contributed-image composition kits.
- Evaluation and compatibility reports.

### Validation

- All 30 standalone evaluation records reproduced exactly
  in the validation runtime.
- Zero regressions among the 21 successful Version 1.0
  evaluation records.
- All 15 additional assets passed file-format validation.
- All 30 original and expanded kits loaded successfully.
- All 25 original test compositions rendered identically
  in the original and expanded data directories.
- All 500 renderer stress-test layouts rendered successfully.
- All 25 original CLIP score and concept comparisons matched.

The original project files and teammate implementations
were not modified.

### Usage

Run the following commands from the repository root.

Install dependencies in an isolated Python environment:

    pip install -r extraction_v1_1/requirements.txt

Reproduce the extraction evaluation:

    python extraction_v1_1/evaluate.py

Optionally assemble the expanded asset directory:

    python extraction_v1_1/setup_assets.py

The setup utility creates data_v1_1/ separately.
It refuses to overwrite an existing target directory.

The original data/ directory remains unchanged.

### Limitations

- The 30 images form a development dataset, not an
  independent test dataset.
- Three hand-drawn images remain unresolved.
- Two extracted squares are classified as rectangles.
- One correctly classified polygon was manually excluded
  from composition kits because of background artifacts.
- The recovered reflective circle has a minor boundary defect.
- Fallback processing uses a higher resolution than the
  original extraction pipeline.
- Exact numerical reproducibility across different
  software environments is not guaranteed.
- Full optimization compatibility and performance comparisons
  for Random Baseline and Genetic Algorithm are outside the
  scope of this contribution.

### Team Project Protection

This extension does not replace the frozen Version 1.0
algorithm, original assets, existing composition kits,
shared notebook, renderer, CLIP implementation,
Random Baseline or Genetic Algorithm.

Existing experiments can continue using their original
inputs and outputs.
