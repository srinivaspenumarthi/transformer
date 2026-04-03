# Concept Transformer Assessment Reproduction Note

This submission contains my patched working copy of the IBM Concept Transformer repository plus a cleaned Kaggle-based notebook documenting exactly what I ran for the assessment.

## Main submission files

- Notebook: `concept_transformer_submission_notebook.ipynb`
- Reproduction note: `ASSESSMENT_README.md`
- Supporting screenshots: `assets/screenshots/`
- Patched repository files: submitted separately with this notebook

## What I ran

I validated the repository in two stages:

1. Local CPU debug run for smoke testing and debugging
2. Kaggle GPU short run for end-to-end training, validation, and test execution

## Dataset

Source:

- https://www.vision.caltech.edu/datasets/cub_200_2011/

Downloaded archive used:

- `Images and annotations`

That archive already includes the extra annotation files the repository expects, including:

- `bounding_boxes.txt`
- `train_test_split.txt`
- `image_class_labels.txt`
- `attributes/image_attribute_labels.txt`
- `parts/part_locs.txt`

Expected relative layout:

```text
data/
  CUB_200_2011/
    images/
    images.txt
    image_class_labels.txt
    train_test_split.txt
    bounding_boxes.txt
    attributes.txt
    attributes/
      image_attribute_labels.txt
    parts/
      part_locs.txt
```

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Commands I ran

Local CPU debug run:

```bash
python cvit_cub.py --data_dir data --debug --max_epochs 1 --batch_size 1 --num_workers 0
```

Main Kaggle GPU run:

```bash
MPLBACKEND=Agg /kaggle/working/miniconda/envs/ctc39/bin/python /kaggle/working/concept_transformer/cvit_cub.py --data_dir /kaggle/working/concept_transformer/data --max_epochs 1 --batch_size 4 --num_workers 2
```

## Final metrics

Local CPU debug test metrics:

- Test Accuracy: `0.0`
- Test Cross-Entropy Loss: `5.283599853515625`
- Test Explanation Loss: `1.812974214553833`
- Test L1 Sparsity Loss: `0.24522601068019867`

Kaggle GPU 1-epoch test metrics:

- Test Accuracy: `0.005177770275622606`
- Test Cross-Entropy Loss: `5.29856538772583`
- Test Explanation Loss: `0.8228492140769958`
- Test L1 Sparsity Loss: `0.24521610140800476`

## Issues encountered and how I resolved them

I hit several real compatibility and runtime issues while getting the repository to run:

1. Apple Silicon scientific-stack dependency issues
- The original pinned versions were fragile on macOS / arm64.
- I adjusted `requirements.txt` so the local environment could install compatible scientific packages.

2. `torchvision` image extension warning on local macOS
- Local runs showed a missing `libpng` warning from `torchvision`.
- This warning did not block the training script, so I documented it and proceeded.

3. Modern pandas parsing failure in the CUB loader
- The repository expected older parsing behavior for the attribute annotation file.
- I patched `data/cub2011parts.py` to read the needed columns robustly with current pandas.

4. Repeated preprocessing / non-resumable cropping behavior
- The original image-cropping path was not ideal for interrupted or repeated runs.
- I updated `data/cub2011parts.py` so cropping is resumable and safer to rerun.

5. `batch_size=1` explanation-loss indexing bug
- The original code used `.squeeze()` and accidentally dropped the batch dimension.
- I patched `ctc/ctc.py` to use `.squeeze(-1)` so debug runs with batch size 1 work correctly.

6. Debug-mode Lightning `.test()` checkpoint issue
- `fast_dev_run=True` does not produce a checkpoint, but the script still called `trainer.test()` as if one existed.
- I patched `cvit_cub.py` so debug mode tests the in-memory model directly.

7. Hosted notebook Python-version mismatch
- Both Colab and Kaggle defaulted to newer Python versions that were incompatible with the repository's original dependency stack.
- On Kaggle, I created a dedicated Conda Python 3.9 environment inside the notebook.

8. `torch` / `torchvision` version mismatch in the original requirements
- The pinned pair in the repository was inconsistent for the hosted environment I used.
- On Kaggle, I installed a compatible pair manually: `torch==1.10.2` and `torchvision==0.11.3`.

9. `pl_bolts` / Matplotlib backend incompatibility in Kaggle
- Importing `pl_bolts` triggered a Matplotlib-inline compatibility error.
- I pinned compatible plotting packages and used the `Agg` backend.

10. Apex / multi-GPU trainer assumption in Kaggle
- The original trainer path attempted an Apex AMP / multi-GPU configuration that was not available.
- I patched `ctc/ctc_model.py` to use a simpler single-GPU FP32 path.

## Files I patched

- `requirements.txt`
- `data/cub2011parts.py`
- `ctc/ctc.py`
- `cvit_cub.py`
- `ctc/ctc_model.py`

## Notes on interpretation

- The Kaggle run used only `1` epoch and was meant as a practical end-to-end reproducibility run, not a full paper-level accuracy reproduction.
- The notebook includes real training logs, saved outputs, and a reconstructed inline loss plot from the executed Kaggle run.
- The repository did not automatically emit a ready-made CUB concept-attention visualization during my short run, so I did not overstate that result in the notebook.

## How to use this submission

This notebook is intended to be opened from the root of the patched repository included with the submission. The notebook documents both the local debug path and the Kaggle GPU path. The dataset itself and large checkpoints are not included.
