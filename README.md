# CNN From Scratch – Multi-Class Image Classification

This project implements a Convolutional Neural Network entirely from scratch using PyTorch core tensor operations. No predefined neural network layers were used.

## Project Objective

Design a parameter-efficient CNN (≤500k parameters) to classify 16 classes using three complementary image inputs per sample.

## Key Features

- Custom implementation of:
  - Convolution layer (manual unfolding + matrix multiplication)
  - Pooling layers
  - Activation functions (ReLU implemented manually)
  - Normalization layers
  - Fully connected layers
- Multi-input architecture (3 image branches)
- Macro F1-score evaluation
- End-to-end training on Kaggle GPU
- No use of nn.Conv2d, nn.Linear, nn.BatchNorm, etc.

## Architecture Overview

Each input image passes through an independent CNN branch.  
Feature maps are fused using concatenation before final classification layers.

Pipeline:

Input1 → CNN Branch  
Input2 → CNN Branch  
Input3 → CNN Branch  
Concatenate → Fully Connected Layers → Softmax (16 classes)

## Constraints Followed

- No torch.nn predefined layers used
- No functional conv2d used
- No pretrained models
- Parameter count < 500,000
- Only torch.Tensor, autograd, optimizers allowed

## Training Details

- Optimizer: Adam
- Loss: Cross Entropy
- Evaluation: Macro F1 Score
- Hardware: Kaggle Free GPU

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train model:

```bash
python train.py
```

## Results

Macro F1 Score: 94.89  


