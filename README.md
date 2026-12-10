# CS 5660 — Shape Reconstruction and Composition

## Project Overview

This project explores geometric shape extraction, classification, reconstruction, and composition using synthetic and real-world images.

The project is divided into three phases to support modular development, evaluation, reproducibility, and collaboration among team members.

## Project Status

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Dataset preparation and baseline shape extraction | Completed |
| Phase 2 | Algorithm improvements and performance evaluation | Completed |
| Phase 3 | Shape composition and reconstruction | Upcoming |

## Phase 1 — Foundation

- Synthetic shape dataset generation
- Development and test dataset separation
- Shape kit preparation
- Baseline shape extraction
- Real-world image preparation and labeling

## Phase 2 — Algorithm Improvement

- Improved shape extraction and classification
- Real-world image evaluation
- Baseline and improved algorithm comparison
- Regression testing
- Composition kit compatibility validation

The completed extraction algorithms are frozen as Version 1.0 to provide a stable foundation for Phase 3.

## Composition Renderer

The project includes a composition renderer that combines geometric shapes using position, rotation, scaling, visibility, and layer ordering.

The original house composition demonstration contributed by Luis is preserved in the project notebook.

## Reproducibility Validation

Validation performed on December 10, 2026.

| Validation | Result |
|---|---|
| Required output files | 6/6 passed |
| Numerical evaluation comparisons | 4/4 exact matches |
| Composition kit compatibility | 25/25 passed |
| House composition demonstration | Passed |

The cleaned notebook reproduces the previously committed Phase 2 evaluation results.

## Getting Started

1. Open the final project notebook in Google Colab.
2. Connect to a Python runtime.
3. Execute the project setup cell.
4. Run the notebook sequentially.
5. Review the generated evaluation results and visualizations.

The notebook creates an isolated temporary workspace to prevent accidental modifications to the original GitHub repository.

## Collaboration Guidelines

- Preserve validated Phase 1 and Phase 2 algorithms.
- Use separate branches for new development.
- Avoid modifying another contributor's implementation without discussion.
- Validate changes before merging into the main branch.
- Maintain reproducible evaluation results.
- Document new features and algorithm changes.

## Contributors

- **Priyanshi Panchal:** Project development, algorithm improvements, evaluation, notebook consolidation, and reproducibility validation.
- **Luis:** Real-world shape images, composition renderer, and original house composition demonstration.
- **Additional team members:** Contributions to be documented with the team.

## Phase 3 — Next Steps

Phase 3 will build upon the validated extraction algorithms and existing composition renderer to develop and evaluate shape reconstruction and composition methods.

## Academic Context

CS 5660 — California State University, Los Angeles

Academic group project.
