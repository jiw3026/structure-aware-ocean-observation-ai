# Reproducibility & Provenance

## Why this repository separates source from binary artifacts

The recovered task packages contain both source code and large saved LightGBM boosters. The main Git repository keeps the source/configuration/history readable, while large model binaries are kept out of normal Git history.

For exact leaderboard replay, restore the original private `models/` directories (or later download them from a GitHub Release if published).

## Verified MD5 outputs

- Q1: `1e1df5a2080fa3f0a38b2b819a640b8f`
- Q2: `6e03749165cbb0b4afed30ddb9b9ba82`
- Q3: `74484a49e0b1dcd75b1ec3ead997d289`

These hashes are recorded in the recovered `BUILD_INFO.json` files and the original per-task READMEs.

## Validation design

### Q1
- station-year OOF split (rather than random row split)
- synthetic anomaly augmentation in the training path
- final temporal post-processing validated out of fold

### Q2
- block validation because 10-minute observations are strongly autocorrelated
- Case A / Case B split by Layer-5 observability
- physical profile post-processing by bracket clipping + PAVA

### Q3
- train examples reconstructed into the same 48 h / 289-step relative-time context as test
- six time-block folds
- 78 h purge to remove context/target overlap around validation boundaries

## Public-release integrity rule

Do not label rewritten code as the original competition source. The files under `repro/` are preserved from the recovered reproducibility packages. Any later cleanup/refactor should live separately (for example under `src_refactored/`) and be described as a refactor.
