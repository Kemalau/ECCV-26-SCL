# Cross-Species Animal Re-Identification with Semantic Consistency Learning

[ECCV 2026 paper](https://arxiv.org/abs/2609.09705) · [Dataset protocols and image lists](splits/README.md)

SCL combines FDSNorm and CNM.
The two configs implement the data protocols in Table 2 and use the training
hyperparameters reported in Section 5.1.

| Config | Training | Evaluation |
|---|---|---|
| [Protocol 1](configs/protocol1.yml) | Wildlife71 seen species | All nine external datasets and PetFace |
| [Protocol 2](configs/protocol2.yml) | All nine external datasets | Wildlife71 seen species and PetFace |

Both protocols use all images from the nine external datasets, including
ELPephants, SealID and GZGC. PetFace follows its official test split.

## Installation

Create an environment and install the Python dependencies:

```bash
conda create -n scl-animal-reid python=3.10 -y
conda activate scl-animal-reid
pip install -r requirements.txt
```

Install a CUDA-compatible PyTorch build for your machine if the default wheel selected by `pip` is not appropriate.

## Prepare the data

Run commands from the repository root. Obtain images from the dataset owners.
Put the processed datasets under `data/ReIDData` or symlink that directory to
your data root. Paths in [splits/](splits/) are relative to this root.

```text
data/ReIDData/
  wildlife71/train/<species>/
  panda1/   elephant/   seal/   ATRW/   shark/
  GZGC/giraffe/   GZGC/zebra/
  PetFace/images/<species>/<identity>/
```

Use both train and test subdirectories for the seven processed domains in the
middle two lines. For HyenaID2022, LeopardID2022 and SeaTurtleID2022,
follow the paths in [external9.csv](splits/external9.csv). The CSV files define
identity membership. Keep leading spaces
in filenames. For a different layout, edit only the relative_path column in a
copy of the manifests and pass `DATASETS.SPLIT_DIR /path/to/copy`. The release
does not include the original raw-image cropping or renaming pipeline.

Run the manifest and retrieval tests without images, or set REID_ROOT to also
check local training paths and decode an image from each evaluation domain.

```bash
python -m unittest discover -s tests
REID_ROOT=data/ReIDData python -m unittest discover -s tests
```

## Train

Place the ImageNet-1K ViT-B/16 initialization at
`pretrained/jx_vit_base_p16_224-80ecf9dd.pth`. Run either command on four GPUs.

```bash
torchrun --standalone --nproc_per_node=4 train.py --config_file configs/protocol1.yml
torchrun --standalone --nproc_per_node=4 train.py --config_file configs/protocol2.yml
```

Both configs use 256 × 256 inputs, SGD, 60 epochs, initial LR 0.004 with cosine
decay, and a global batch of 128 (8 identities × 4 images per GPU). The memory
holds 4,096 features. Same-species retrieval uses 8 neighbors. Cross-species
retrieval uses 8 candidates, reciprocal top-3 verification and a cosine margin
of 0.2. FDSNorm and CNM use three warm-up epochs. Both protocols use an EMA
momentum of 0.993. The ID and triplet loss weights are 1.0 each. Both
`CNM_LOSS_WEIGHT` and `CNM_CROSS_SPECIES_WEIGHT` are 3.0.

## Evaluate

Use the plain model state saved by training. Evaluation checks that the weights
match the selected architecture and training classifier. It embeds each pool
once, removes each query itself, retains same-camera matches and skips queries
without a positive. Rankings are computed in blocks to limit memory usage.
Results are logged separately for each domain.

```bash
python test.py --config_file configs/protocol1.yml --model_path outputs/protocol1/transformer_60.pth
python test.py --config_file configs/protocol2.yml --model_path outputs/protocol2/transformer_60.pth
```

To evaluate a single domain, override both lists together.

```bash
python test.py --config_file configs/protocol1.yml --model_path outputs/protocol1/transformer_60.pth \
  DATASETS.TEST_COMBINE_NAMES "['external9:SealID']" DATASETS.TEST_ROOTS "['data/ReIDData']"
```
