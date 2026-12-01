# ConvRoute-ViT

# ConvRoute-ViT: Convolutional Token Routing for Efficient Vision Transformers

Official implementation of **ConvRoute-ViT**, a convolutional token routing framework for efficient Vision Transformers.

**Paper:** Read the paper [here](https://arxiv.org/abs/2610.38284)

**Authors:** Manish Das, Shiv Ram Dubey, and Satish Kumar Singh

**Institution:** Indian Institute of Information Technology Allahabad (IIIT Allahabad), Prayagraj, India.

## Overview

Vision Transformers (ViTs) achieve strong performance in visual recognition tasks. However, their self-attention mechanism introduces quadratic computational complexity with respect to the number of input tokens.

To address this challenge, we propose **ConvRoute-ViT**, a convolutional token routing framework that reduces token redundancy while preserving useful contextual information.

The proposed method employs a hierarchical dual-stage routing mechanism that:

- Identifies informative patch tokens using CLS-token attention scores.
- Retains important tokens for subsequent transformer processing.
- Compresses less informative tokens using depthwise and pointwise convolutions.
- Generates compact ConvSummary tokens using adaptive average pooling.
- Progressively reduces token redundancy across transformer layers.


