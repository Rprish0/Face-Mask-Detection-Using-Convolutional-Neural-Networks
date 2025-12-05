# Face Mask Detection Using Convolutional Neural Networks and Transfer Learning
### Name - Rishabh Pathak & Bhavleen
### Group 4
### Course - AAI 521 Computer Vision

---

## 📌 Overview
This project builds a complete **binary image classification system** that determines whether a face is wearing a **mask** or **no mask**.  
To guarantee reproducibility, originality, and efficient execution on low-resource hardware (such as a 4 GB RAM laptop), the entire dataset is **programmatically generated** using synthetic cartoon-like face images.

The project demonstrates:

- Synthetic dataset generation (800+ images)  
- A baseline **Custom CNN**  
- A **MobileNetV2 Transfer Learning** pipeline  
- Fine-tuning of the final convolution layers  
- **Grad-CAM** explainability  
- A post-hoc **accuracy improvement module** using enhanced synthetic masks  
- End-to-end reproducible training, validation, and evaluation  

This repository contains all code, models, explanations, and visualizations needed to run and understand the full pipeline.

---

## 🧪 Synthetic Dataset Generation
The dataset is generated inside the notebook and includes:

- Circular cartoon faces  
- Eyes, nose, mouth  
- Curved masks (or no mask)  
- Shading and color variations  
- Mask straps and shape curvature  
- Random perturbations for diversity  

### Why synthetic data?
- 100% original (no copyright issues)  
- Fully reproducible  
- Lightweight and fast  
- Controlled variation for experimentation  
- Suitable for constrained hardware  

The dataset is automatically split into:

- **70% Train**  
- **15% Validation**  
- **15% Test**

---

## 🧱 Models Implemented

### 1️⃣ **Baseline Custom CNN**
A lightweight 3-block CNN model used as a performance baseline.

**Architecture Highlights:**
- 3 convolution layers  
- MaxPooling  
- GlobalAveragePooling  
- Dense layer + Sigmoid output  

---

### 2️⃣ **MobileNetV2 Transfer Learning**
MobileNetV2 (ImageNet pretrained) is used as a feature extractor.

Training stages:

1. **Freeze base layers**, train only the classifier head  
2. **Unfreeze final layers**, fine-tune with lower learning rate  

Outperforms the baseline CNN significantly.

---

## 📊 Training & Evaluation
Models are evaluated using:

- Accuracy  
- Precision  
- Recall  
- F1-score  
- Confusion matrix  
- Grad-CAM visualizations  

Validation is performed after every epoch, and best weights are saved.

---

## 🔍 Explainability — Grad-CAM
Grad-CAM is implemented to highlight which spatial regions contributed most to the model’s prediction.

Key tasks completed:

- Identify last convolution layer  
- Safe gradient extraction  
- Heatmap generation  
- Image + heatmap blending  
- Fully robust implementation (no OpenCV shape errors)

Grad-CAM provides valuable insights on whether the model focuses on mask-covered regions.

---

## 🛠️ Post-Hoc Correction Module (Improvement Step)
To further enhance accuracy, an optional module is included:

- Generates **enhanced mask images** (curved masks, straps, shading)  
- Extracts high-level features using MobileNetV2  
- Trains a **Logistic Regression** correction head  
- Improves classification reliability without altering original model  

This demonstrates advanced refinement techniques.

---

## 📁 Project Structure

project/
│
├── README.md
├── Final-Project-AAI-521-Group-4.ipynb # Full project notebook


---

## 🖥️ Dependencies
Install required libraries:

```bash
pip install tensorflow numpy pandas matplotlib pillow scikit-learn opencv-python


