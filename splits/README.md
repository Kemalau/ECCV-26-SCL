# Dataset protocols and image lists

These manifests follow [Section 4 of the paper](https://arxiv.org/html/2609.09705v1).
They contain image paths and labels. Obtain the images from the dataset providers.

| Protocol | Train | Evaluate |
|---|---|---|
| 1 | wildlife71.csv | external9.csv and petface/ |
| 2 | external9.csv | wildlife71.csv and petface/ |

## Using the manifests

- **Wildlife71** uses the official seen-species list from `partitions.pkl`.
- **External datasets** use all available images. For ELPephants, SealID and GZGC, pool the original train and test folders. Evaluate GZGC zebra and giraffe separately.
- **PetFace** uses the official test list for each species. Paths in `petface/<species>.txt` are relative to `PetFace/images`.

CSV paths are relative to `ReIDData`. Preserve spaces in filenames and use
`(domain, local_id)` as the identity key. Each evaluation domain uses the same
image pool for query and gallery. The evaluator excludes self-matches.
