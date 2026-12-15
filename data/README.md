# Data

Datasets are **not** committed to this repository because of their size and licensing. Download them yourself and place them here.

## SUIM (Semantic Segmentation of Underwater Imagery)

Download SUIM from the official project page: https://irvlab.cs.umn.edu/resources/suim-dataset

Extract it so the folder looks like this:

```
data/
└── suim/
    ├── train_val/
    │   ├── images/   # *.jpg  underwater photographs
    │   └── masks/    # *.bmp  colour-coded segmentation masks
    └── TEST/
        ├── images/
        └── masks/
```

Each image and its mask share a file stem, for example `images/d_r_122_.jpg` ↔ `masks/d_r_122_.bmp`. Only matching pairs give a valid localisation score.

ABYSS-X does not need SUIM's `Benchmark_Evaluation/` or `Checkpoint_Data/` folders (pretrained segmentation models).

## Citation

```bibtex
@inproceedings{islam2020suim,
  title     = {Semantic Segmentation of Underwater Imagery: Dataset and Benchmark},
  author    = {Islam, Md Jahidul and Edge, Chelsey and Xiao, Yuyang and Luo, Peigen and
               Mehtaz, Muntaqim and Morse, Christopher and Enan, Sadman Sakib and Sattar, Junaed},
  booktitle = {IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2020}
}
```
