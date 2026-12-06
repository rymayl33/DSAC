# DSAC: Differentiable RANSAC for Camera Localization

MATLAB implementation of a simplified DSAC framework for CAP 6419 – 3D Computer Vision. The project compares classical RANSAC, DSAC, and SoftAM using synthetic and depth-derived 2D–3D correspondences with simulated noise and outliers.

## Requirements

- MATLAB R2026b
- Computer Vision, Deep Learning, Optimization, and Image Processing Toolboxes

Run all commands from the project root:

```matlab
addpath(genpath(pwd))
```

## Dataset

Download the Office scene from [Microsoft 7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) and extract it into `data/office/`, with sequence folders `seq-01` through `seq-10` directly inside. Each sequence contains color images, depth images, and pose files.

Training uses sequences 1, 3, 4, 5, and 8 (100 frames); validation uses sequence 10 (20 frames); testing uses sequences 2, 6, 7, and 9 (50 frames).

## Reproducing Results

Set `smokeTest = false` in scripts containing that option. Configuration parameters and random seeds are defined in `config.m` and `data/officeConfig.m`.

### 1. Prepare data and train models

```matlab
run('experiments/prepareOfficeDataset.m')
run('experiments/prepareOfficeRefinementCache.m')
run('experiments/trainOfficeComponentwise.m')
run('experiments/trainOfficeDSAC.m')
run('experiments/trainOfficeSoftAM.m')
run('experiments/trainOfficeRefinedDSAC.m')
run('experiments/trainOfficeComponentwiseLinear.m')
run('experiments/trainOfficeLinearRefinedDSAC.m')
run('experiments/trainOfficeLinearSoftAM.m')
```

Processed datasets are stored in `data/processed/office/` and the seven best-validation model checkpoints in `results/checkpoints/office/` (including `linear_targets/`). Skip training if these checkpoints are already provided.

### 2. Run evaluation and additional experiments

```matlab
run('experiments/testOfficeRANSAC.m')
run('experiments/evaluateOfficeRefinedSoftAM.m')
run('experiments/testOfficeOutlierRobustness.m')
run('experiments/testOfficeHypothesisCount.m')
run('experiments/evaluateOfficeTest.m')
```

### 3. Generate report figures

```matlab
run('figures/plotImplementationDiagram.m')
run('figures/plotOfficeExample.m')
run('figures/plotPaperResults.m')
```

Numerical results are saved in `results/office/`, final test tables in `results/office/test/`, and report figures in `paper/figures/`.

## Code Organization

| Directory | Contents |
|---|---|
| `data/` | Scene generation, dataset preparation, refinement caching |
| `geometry/` | Projection, PnP hypothesis generation, pose refinement |
| `methods/` | RANSAC, DSAC, and SoftAM selection |
| `training/` | Scoring network, losses, training and evaluation |
| `evaluation/` | Pose error metrics |
| `experiments/` | Training scripts, tests, and ablations |
| `figures/` | Report figure generation |

Optional synthetic experiments can be run using `prepareDataset.m`, `trainComponentwise.m`, `trainDSAC.m`, and `trainSoftAM.m` in `experiments/`.

## Implementation Notes

The implementation uses 200 correspondences and 256 accepted hypotheses per frame. A lightweight MLP scores sorted reprojection errors. Both linear and logarithmic pretraining targets are evaluated, along with refinement-aware DSAC training. Unlike the original paper, correspondences are constructed using depth and ground-truth poses rather than learned RGB scene coordinates; only the scoring network is trained.

## Reference

E. Brachmann et al., [DSAC – Differentiable RANSAC for Camera Localization](https://arxiv.org/abs/1611.05705), CVPR 2017.
