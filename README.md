# CSE445-Machine-Learning-Project
Project Overview

Training a convolutional neural network from scratch on small datasets can easily overfit or require heavy compute. This task leverages MobileNetV2 pretrained on ImageNet as a lightweight feature extractor and adapts it to the 5-class animal dataset through a two-phase training strategy (frozen head training followed by selective top-layer fine-tuning).

Key Features
Colab & Drive Ready: Automatically mounts Google Drive, extracts dataset.zip to Colab's fast local SSD (/content/local_dataset), and auto-detects the class root folder (avoiding read-only Drive shortcut errors and nested dataset/dataset/ path issues).
Image Sanitization: Validates every image with Pillow, safely re-encoding non-RGB or unsupported formats (such as WebP, GIF, CMYK, or RGBA/palette PNGs) into clean 3-channel RGB without filename collisions, and skips corrupted files.
Stratified Split & Class Balancing: Uses a reproducible 70% Train / 15% Validation / 15% Test stratified split (seed = 42) and computes balanced class_weight values to handle uneven class counts.
Built-in Preprocessing & Augmentation: Resizes images to 224 × 224, applies live data augmentation (RandomFlip, RandomRotation, RandomZoom, RandomContrast), and rescales pixel values to [-1, 1] inside the model graph.
Two-Phase Transfer Learning:
Phase 1 (Feature Extraction): Freezes the MobileNetV2 backbone and trains the custom classification head (Adam, lr = 1e-3, up to 15 epochs).
Phase 2 (Fine-Tuning): Unfreezes the top 30 non-BatchNormalization layers and fine-tunes gently (Adam, lr = 1e-5, up to 10 epochs) while keeping BatchNormalization layers frozen.
Best Checkpoint Evaluation & Inference: Automatically selects the checkpoint (Phase 1 vs. Phase 2) with the lowest validation loss, reports Test Accuracy, Macro F1-Score, Classification Report, and Confusion Matrix, saves .keras + class_names.json, and runs inference checks on examples/.
Model Architecture
text
Input (224 × 224 × 3, [0, 255])
  ├── Data Augmentation (RandomFlip, RandomRotation 0.10, RandomZoom 0.10, RandomContrast 0.10)
  ├── Rescaling (scale = 1/127.5, offset = -1.0 → [-1, 1])
  ├── MobileNetV2 Backbone (ImageNet weights, include_top=False)
  ├── GlobalAveragePooling2D
  ├── BatchNormalization
  ├── Dropout (0.3)
  ├── Dense (128, ReLU)
  ├── Dropout (0.2)
  └── Dense (5, Softmax) → [cat, cow, dog, lamb, zebra]
Dataset
Classes (5): cat, cow, dog, lamb, zebra
Google Drive Dataset Link: Dataset Folder (445) (dataset.zip)

Expected extracted folder layout:

text
dataset/
├── cat/
├── cow/
├── dog/
├── lamb/
└── zebra/
How to Run (Google Colab)
Add a shortcut of the shared Drive folder (dataset.zip) into your My Drive (e.g., MyDrive/dataset/dataset.zip).
Open Google Colab and upload MobileNetV2_Animal_Classifier_FIXED.ipynb (File → Upload notebook).
Enable GPU: Runtime → Change runtime type → T4 GPU → Save.
Click Runtime → Run all and grant Google Drive access when prompted in Step 2.
Generated Outputs

After running all cells, the notebook saves the following artifacts (to MyDrive/mobilenetv2_outputs/ in Colab or outputs/mobilenetv2/ locally):

File	Description
mobilenetv2_phase1_best.keras	Best checkpoint from Phase 1 (frozen backbone)
mobilenetv2_phase2_best.keras	Best checkpoint from Phase 2 (fine-tuned top layers)
mobilenetv2_animal_classifier.keras	Final exported model (lowest validation loss)
class_names.json	Ordered class index mapping (cat, cow, dog, lamb, zebra)
mobilenetv2_training_curves.png	Combined Phase 1 + Phase 2 Accuracy & Loss curves
mobilenetv2_confusion_matrix.png	Test set confusion matrix plot
Results Summary

(Update this table with your observed Colab outputs after running the notebook.)

Metric	Value
Test Loss	<fill after run>
Test Accuracy	<fill after run>%
Macro F1-Score	<fill after run>
