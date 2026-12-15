# Verified source findings

## AquaticCLIP

Official repository: https://github.com/BasitAlawode/AquaticCLIP

The repository identifies AquaticCLIP as a contrastive language-image pretraining model for aquatic scene understanding. It describes a 2 million image-text dataset, a prompt-guided vision encoder, and a vision-guided text encoder. The README states that the full dataset is not public, the available partial data exceed 65,000 image-caption pairs, and the setup was tested only on Linux. The repository contains `environment.yml`, `train_inference.ipynb`, and model-related folders, but not a simple universal Hugging Face `from_pretrained()` interface. The implementation therefore uses a backend adapter and a CLIP-compatible fallback only for pipeline debugging.

Paper: https://arxiv.org/abs/2502.01785

## UIEB

Official dataset page: https://li-chongyi.github.io/proj_benchmark.html

The UIEB page states that the benchmark contains 950 real-world underwater images: 890 images with corresponding high-quality reference images and 60 challenging images without satisfactory reference images. The dataset is for academic use and redistribution is forbidden. UIEB is an enhancement benchmark, not a semantic object-detection or segmentation benchmark. Consequently, ABYSS-X uses raw/reference explanation stability and perturbation faithfulness as primary evaluation signals; object-mask IoU is not claimed unless an auxiliary annotated dataset is added.

Paper citation: Li, Guo, Ren, Cong, Hou, Kwong, and Tao, “An Underwater Image Enhancement Benchmark Dataset and Beyond,” IEEE Transactions on Image Processing, 2019. The author-year citation is Li et al. (2019).
