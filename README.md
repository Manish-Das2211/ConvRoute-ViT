# ConvRoute-ViT: Convolutional Token Routing for Efficient Vision Transformers
<badge> Our paper has been accepted at IEEE Region 10 Conference (TENCON) 2026 !!! <\badge>


Official implementation of **ConvRoute-ViT**, a convolutional token routing framework for efficient Vision Transformers.

**Paper:** [Read the paper on arXiv](https://arxiv.org/abs/2610.38284)

**Authors:** Manish Das, Shiv Ram Dubey, and Satish Kumar Singh

**Institution:** Indian Institute of Information Technology Allahabad (IIIT Allahabad), Prayagraj, India.

---

## Overview

Vision Transformers (ViTs) achieve strong performance in visual recognition tasks. However, their self-attention mechanism introduces quadratic computational complexity with respect to the number of input tokens.

To address this challenge, we propose **ConvRoute-ViT**, a convolutional token routing framework that reduces token redundancy while preserving useful contextual information.

The proposed method employs a hierarchical dual-stage routing mechanism that:

- Identifies informative patch tokens using CLS-token attention scores.
- Retains important tokens for subsequent transformer processing.
- Compresses less informative tokens using depthwise and pointwise convolutions.
- Generates compact ConvSummary tokens using adaptive average pooling.
- Progressively reduces token redundancy across transformer layers.

---

## 1. Dataset Directory Structure

Download the datasets and place them inside the `dataset/` directory in the repository.

The expected organization is:

```text
ConvRoute-ViT/
│
├── main.py
│
├── models/── conv_route.py 
├── utils/
│
├── dataset/
│   │
│   ├── cifar-100-python/
│   │   ├── train
│   │   ├── test
│   │   └── meta
│   │
│   └── tiny-imagenet-200/
│       ├── train/
│       │   ├── n01443537/
│       │   ├── n01629819/
│       │   └── ...
│       │
│       ├── val/
│       │   ├── images/
│       │   └── val_annotations.txt
│       │
│       ├── wnids.txt
│       └── words.txt
│
├── CheckpointsResults/
│
├── README.md
└── LICENSE
```

### Dataset Preparation

- **CIFAR-100:** Download from the [official CIFAR-100 website](https://www.cs.toronto.edu/~kriz/cifar.html) and extract it into `dataset/`.
- **TinyImageNet:** Download from the [official ImageNet website](https://www.image-net.org/) and extract it into `dataset/tiny-imagenet-200/`.

The dataset root is specified using `--data_path ./dataset`.

The dataset loader handles dataset loading and preprocessing. TinyImageNet validation images should be organized into class-specific directories if the loader uses `ImageFolder`.

---

## 2. Installation

### Clone the Repository

```bash
git clone https://github.com/Manish-Das2211/ConvRoute-ViT.git
```

Enter the cloned repository:

```bash
cd ConvRoute-ViT
```

### Create and Activate the Environment

```bash
conda create -n convroute python=3.10 -y

conda activate convroute
```

### Install Dependencies

```bash
pip install torch torchvision

pip install numpy pillow tqdm matplotlib scikit-learn

pip install einops colorama torchsummary tensorboard
```

Install any additional dependencies required by the utility modules.

---

## 3. Training

### CIFAR-100

Run the following command to train ConvRoute-ViT on CIFAR-100:

```bash
python main.py \
    --model vit_convroute \
    --dataset CIFAR100 \
    --data_path ./dataset \
    --epochs 100 \
    --warmup 10 \
    --batch_size 128 \
    --lr 0.003 \
    --weight-decay 0.05 \
    --workers 4 \
    --gpu 0 \
    --exp_name ConvRoute_CIFAR100
```

### TinyImageNet

Run the following command to train ConvRoute-ViT on TinyImageNet:

```bash
python main.py \
    --model vit_convroute \
    --dataset T-IMNET \
    --data_path ./dataset \
    --epochs 100 \
    --warmup 10 \
    --batch_size 128 \
    --lr 0.003 \
    --weight-decay 0.05 \
    --workers 4 \
    --gpu 0 \
    --exp_name ConvRoute_TinyImageNet
```

---

## 4. Checkpoints and Logs

Training checkpoints and experimental results are automatically saved under:

```text
CheckpointsResults/
```

The training script saves:

- `checkpoint.pth` – Latest training checkpoint.
- `best.pth` – Best-performing model checkpoint.
- `results.txt` – Training and validation results.
- `history.csv` – Training log history.

---

## 5. Resume Training

To resume training from a previously saved checkpoint, use:

```bash
python main.py \
    --model vit_convroute \
    --dataset CIFAR100 \
    --data_path ./dataset \
    --epochs 100 \
    --warmup 10 \
    --batch_size 128 \
    --lr 0.003 \
    --weight-decay 0.05 \
    --workers 4 \
    --gpu 0 \
    --exp_name ConvRoute_CIFAR100 \
    --resume
```

---

## 6. Citation

If you use ConvRoute-ViT in your research, please cite our paper:

**ConvRoute-ViT: Convolutional Token Routing for Efficient Vision Transformers**

**Authors:** Manish Das, Shiv Ram Dubey, and Satish Kumar Singh.

**arXiv:** [https://arxiv.org/abs/2610.38284](https://arxiv.org/abs/2610.38284)

### BibTeX

```bibtex
@misc{das2026convroutevit,
  title={ConvRoute-ViT: Convolutional Token Routing for Efficient Vision Transformers},
  author={Das, Manish and Dubey, Shiv Ram and Singh, Satish Kumar},
  year={2026},
  eprint={2610.38284},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2610.38284}
}
```



## Acknowledgements

This research was conducted at the Computer Vision and Biometrics Lab, Department of Information Technology, Indian Institute of Information Technology Allahabad, Prayagraj, India.
