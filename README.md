# DINO-LesionSeg: A Texture-Aware Framework for 3D Abdominal Lesion Segmentation

> **Note:** This repository is currently anonymized for double-blind peer review. The complete source code, pre-trained weights, and dataset links will be made publicly available upon the acceptance of the paper.

## 📌 Overview
This repository contains the official PyTorch implementation of **DINO-LesionSeg**. 
Our framework addresses the critical issue of "Z-axis drift" in promptable 3D medical image segmentation. By synergizing the interactive geometric priors of **MedSAM2** with the dense, robust semantic texture features of **DINOv2** (upsampled via **AnyUp**), we effectively mitigate semantic blindness in low-contrast and isodense abdominal lesions. A slice-wise Iterative Refinement Network (Recurrent ResUNet) is employed for coarse-to-fine boundary correction.

## ⚙️ Prerequisites and Installation

The code has been tested with Python 3.9+ and PyTorch 2.0+. 

1. Clone this anonymous repository.
2. Install the required dependencies:
```bash
pip install torch torchvision numpy Pillow matplotlib tqdm pandas seaborn