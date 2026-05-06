# Concrete Crack Classification using CNN (TensorFlow/Keras)

## Overview

This project implements a **Convolutional Neural Network (CNN)** to classify concrete surface images as:

- **Positive** → crack present  
- **Negative** → no crack  

The model is trained using **TensorFlow/Keras** and achieves **~99.5% test accuracy** on a balanced dataset of 40,000 images.

This project demonstrates a full deep learning workflow:
- data preprocessing
- model design
- training with regularization
- evaluation with confusion matrices
- HPC (Slurm) execution

---

## Problem Statement

Concrete structures develop cracks over time, which can compromise structural integrity.

This project builds an automated system to:
- detect cracks from images
- classify surfaces reliably
- reduce manual inspection effort

---

## Dataset

- Source: Concrete Crack Images Dataset (Mendeley)
- Total images: **40,000**
  - 20,000 Positive (cracks)
  - 20,000 Negative (no cracks)
- Image size: **227 × 227 RGB**

### Preprocessing:
- Resized to **128 × 128**
- Normalized pixel values to `[0, 1]`
- Stratified split:
  - 70% Training
  - 15% Validation
  - 15% Test

---

## Model Architecture

The CNN consists of:

- 3 Convolutional blocks:
  - Conv2D + ReLU
  - MaxPooling
- Global Average Pooling
- Dense layer (64 units)
- Dropout (0.4–0.5)
- Output layer:
  - 1 neuron with **sigmoid activation**

### Loss & Optimization:
- Loss: **Binary Cross-Entropy**
- Optimizer: **Adam**

---

## Training Strategy

To improve generalization and prevent overfitting:

- **EarlyStopping**
  - patience = 3
  - restores best weights
- **ModelCheckpoint**
  - saves best model based on validation loss

---

## Results

### Performance:
- Training Accuracy: **99.69%**
- Test Accuracy: **99.52%**

### Confusion Matrix (Test):
See reprository for detailed confusion matrix and classification report. Loss plot also indicates good convergence.