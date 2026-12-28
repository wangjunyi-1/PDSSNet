# Prototype-Driven Structure Synergy Network for Remote Sensing Images Segmentation

[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTGRS.2025.3622574-0077B5)](https://doi.org/10.1109/TGRS.2025.3622574) [![IEEE TGRS](https://img.shields.io/badge/IEEE-TGRS-F36C21)](https://ieeexplore.ieee.org/document/11206537) [![PDF Download](https://img.shields.io/badge/PDF-Download-EF4B35?logo=adobeacrobatreader&logoColor=white)](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=11206537)

## 📚 Introduction
Official implementation of **PDSSNet**, a prototype-driven structure synergy network for remote sensing images segmentation.

## 📖 Abstract
In the semantic segmentation of remote sensing
images, acquiring complete ground objects is critical for achieving precise analysis. However, this task is severely hindered
by two major challenges: high intra-class variance and high
inter-class similarity. Traditional methods often yield incomplete
segmentation results due to their inability to effectively unify
class representations and distinguish between similar features.
Even emerging class-guided approaches are limited by coarse
class prototype representations and a neglect of target structural
information. Therefore, this article proposes a prototype-driven
structure synergy network (PDSSNet). The design of this network is based on a core concept: a complete ground object is
jointly defined by its invariant class semantics and its variant
spatial structure. To implement this, we have designed three
key modules. First, the adaptive prototype extraction module
(APEM) ensures semantic accuracy from the source by encoding
the ground truth to extract comprehensive class prototypes. Subsequently, the designed semantic-structure coordination module
(SSCM) follows a hierarchical “semantics-first, structure-second”
principle. This involves first establishing a global semantic
cognition, then leveraging structural information to constrain and
refine the semantic representation, thereby ensuring the integrity
of class information. Finally, the channel similarity adjustment module (CSAM) employs a dynamic step-size adjustment
mechanism to focus on discriminative features between classes.
Extensive experiments demonstrate that PDSSNet outperforms
state-of-the-art methods

## 🏗️ Architecture
<p align="center">
  <img src="Framework.png" alt="PDSSNet Framework" width="100%">
</p>

## 📁 Project Structure

The recommended project structure for training and evaluation is as follows:

```text
PDSSNet/
├── data/                       # Datasets
│   ├── potsdam/
│   └── vaihingen/
│
├── GeoSeg/                     # Main source code
│   ├── config/                 # Configuration files
│   │   ├── potsdam/
│   │   │   └── pdssnet.py
│   │   └── vaihingen/
│   │       └── pdssnet.py
│   ├── geoseg/
│   │   ├── datasets/           # Dataset loading and transformations
│   │   ├── losses/             # Loss functions
│   │   └── models/             # Model architectures
│   ├── tools/                  # Utility functions
│   ├── train.py                # Training script
│   └── test.py                 # Evaluation script
│
├── fig_results/                # Prediction results
├── lightning_logs/             # Training logs
├── model_weights/              # Trained model checkpoints
├── Framework.png
├── README.md
└── requirements.txt
```
---

## 📥 Datasets and Data Preparation

We conduct experiments on the ISPRS Vaihingen and ISPRS Potsdam datasets. The original datasets can be downloaded from their official websites:

- [ISPRS Vaihingen](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-vaihingen.aspx)
- [ISPRS Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx)

Please follow [GeoSeg](https://github.com/WangLibo1995/GeoSeg) for dataset preprocessing and organize the processed datasets as follows:

```text
data/
├── vaihingen/
│   ├── train/
│   │   ├── images_1024/
│   │   └── masks_1024/
│   └── test/
│       ├── images_1024/
│       └── masks_1024/
└── potsdam/
    ├── train/
    │   ├── images_1024/
    │   └── masks_1024/
    └── test/
        ├── images_1024/
        └── masks_1024/
```

Images should be stored in `.tif` format and segmentation masks in `.png` format with class-index labels.

Dataset paths and experimental settings are specified in `GeoSeg/config/`, while data loading and transformations are implemented in `GeoSeg/geoseg/datasets/`.

## 🛠️ Installation

PDSSNet is implemented in PyTorch. We recommend using Conda to create an isolated Python environment.

```bash
# Clone the repository
git clone https://github.com/wangjunyi-1/PDSSNet.git
cd PDSSNet

# Create and activate the environment
conda create -n pdssnet python=3.8 -y
conda activate pdssnet

# Install the required packages
python -m pip install pip==24.0
python -m pip install -r requirements.txt
```

## 🚀 Training and Evaluation

Dataset-specific configurations are provided under `GeoSeg/config/`.

### Training

PDSSNet uses an ImageNet-pretrained ConvNeXt-Tiny backbone. The pretrained weights are loaded through `timm`.

```bash
# Train on the Vaihingen dataset
python GeoSeg/train.py \
    -c GeoSeg/config/vaihingen/pdssnet.py

# Train on the Potsdam dataset
python GeoSeg/train.py \
    -c GeoSeg/config/potsdam/pdssnet.py
```

### Evaluation

Before evaluation, ensure that `weights_path` and `test_weights_name` in the corresponding configuration file point to the desired checkpoint.

```bash
# Evaluate on the Vaihingen dataset
python GeoSeg/test.py \
    -c GeoSeg/config/vaihingen/pdssnet.py \
    -o fig_results/vaihingen/pdssnet \
    -t d4 \
    --rgb

# Evaluate on the Potsdam dataset
python GeoSeg/test.py \
    -c GeoSeg/config/potsdam/pdssnet.py \
    -o fig_results/potsdam/pdssnet \
    -t d4 \
    --rgb
```

The `-t d4` option enables test-time augmentation, while `--rgb` saves colorized segmentation results.


## 📝 Citing PDSSNet

If you find PDSSNet useful in your research, please cite our [paper](https://ieeexplore.ieee.org/document/11206537):

```bibtex
@ARTICLE{PDSSNet,
  author={Wang, Junyi and Li, Jinjiang and Fan, Guodong and Ju, Yakun and Fang, Xiang and Kot, Alex C.},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={{Prototype-Driven Structure Synergy Network for Remote Sensing Images Segmentation}},
  year={2025},
  volume={63},
  pages={1--16},
  doi={10.1109/TGRS.2025.3622574}
}
```
## 🙏 Acknowledgements

This project is built upon [GeoSeg](https://github.com/WangLibo1995/GeoSeg). We sincerely thank the authors and contributors for their excellent work and for making their code publicly available.

