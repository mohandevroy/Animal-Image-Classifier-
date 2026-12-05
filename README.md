# CSE445-Machine-Learning-Project
# 🐾 Animal Image Classification Using MobileNetV2

A **Transfer Learning-based Animal Image Classification System** built using **MobileNetV2, TensorFlow, and Keras**. The model classifies animal images into five categories: `Cat`, `Cow`, `Dog`, `Lamb`, and `Zebra`.

## 📌 Project Overview

Training a Convolutional Neural Network (CNN) from scratch on a relatively small dataset can lead to overfitting and require significant computational resources.

This project addresses these challenges by leveraging **MobileNetV2 pretrained on ImageNet** as a feature extractor and adapting it to a five-class animal image classification task through a two-phase transfer learning strategy.

The system first trains a custom classification head while keeping the pretrained backbone frozen. It then selectively fine-tunes the top layers of MobileNetV2 to improve classification performance.

### ✨ Key Features

- **Google Colab & Google Drive Integration:** Automatically mounts Google Drive and extracts `dataset.zip` to Colab's local storage for faster processing.
- **Automatic Dataset Detection:** Detects the correct dataset root directory and handles nested folder structures.
- **Image Sanitization:** Uses Pillow to validate images and convert unsupported formats, including WebP, GIF, CMYK, RGBA, and palette images, into standard RGB images. Corrupted images are skipped.
- **Stratified Dataset Splitting:** Splits the dataset into 70% training, 15% validation, and 15% testing using a fixed random seed (`42`).
- **Class Imbalance Handling:** Calculates balanced class weights to reduce the impact of uneven class distributions.
- **Data Augmentation:** Applies random flipping, rotation, zooming, and contrast adjustment to improve model generalization.
- **Two-Phase Transfer Learning:** Combines feature extraction and selective fine-tuning.
- **Model Evaluation:** Evaluates the final model using Test Accuracy, Macro F1-Score, Classification Report, and Confusion Matrix.
- **Model Export:** Saves the trained model in `.keras` format along with class mapping information for future inference.

---

## 🧠 Model Architecture

The project uses MobileNetV2 with ImageNet pretrained weights as the backbone and a custom classification head for five-class prediction.

### Architecture Pipeline

```text
Input Image (224 × 224 × 3)
          |
          v
Data Augmentation
(RandomFlip, RandomRotation,
 RandomZoom, RandomContrast)
          |
          v
Rescaling
(Values normalized to [-1, 1])
          |
          v
MobileNetV2 Backbone
(ImageNet Pretrained Weights)
          |
          v
GlobalAveragePooling2D
          |
          v
BatchNormalization
          |
          v
Dropout (0.3)
          |
          v
Dense Layer (128, ReLU)
          |
          v
Dropout (0.2)
          |
          v
Dense Layer (5, Softmax)
          |
          v
Predicted Animal Class
```

### Model Configuration

| Component | Configuration |
|---|---|
| Base Model | MobileNetV2 |
| Pretrained Weights | ImageNet |
| Input Shape | 224 × 224 × 3 |
| Pooling | GlobalAveragePooling2D |
| Hidden Dense Layer | 128 Neurons |
| Activation | ReLU |
| Output Layer | 5 Neurons |
| Output Activation | Softmax |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |
| Dropout | 0.3 and 0.2 |

---

## 🔄 Two-Phase Transfer Learning Strategy

The training process consists of two phases.

### Phase 1: Feature Extraction

In the first phase, the entire MobileNetV2 backbone is frozen, and only the custom classification head is trained.

**Configuration:**
- Backbone: Frozen
- Optimizer: Adam
- Learning Rate: `0.001`
- Maximum Epochs: `15`

**Objective:** Learn task-specific animal features using the pretrained ImageNet representations without modifying the original backbone weights.

### Phase 2: Fine-Tuning

In the second phase, the top 30 eligible layers of MobileNetV2 are unfrozen for additional training.

BatchNormalization layers remain frozen to maintain training stability.

**Configuration:**
- Trainable Layers: Top 30 eligible non-BatchNormalization layers
- BatchNormalization: Frozen
- Optimizer: Adam
- Learning Rate: `0.00001`
- Maximum Epochs: `10`

**Objective:** Adapt the pretrained feature representations to the specific characteristics of the animal dataset.

The best model checkpoint is selected by comparing validation loss across both training phases.

---

## 📂 Dataset

The dataset contains five animal categories.

| Class | Description |
|---|---|
| `cat` | Cat images |
| `cow` | Cow images |
| `dog` | Dog images |
| `lamb` | Lamb images |
| `zebra` | Zebra images |

**Dataset Source:** [Google Drive – Animal Image Dataset](https://drive.google.com/drive/folders/1SdRlRL4PUU4nPxfkYQYQNeQKAIEO4JkF)

**Dataset Archive:** `dataset.zip`

### Expected Dataset Structure

```text
dataset/
│
├── cat/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
│
├── cow/
│   ├── image1.jpg
│   └── ...
│
├── dog/
│   ├── image1.jpg
│   └── ...
│
├── lamb/
│   ├── image1.jpg
│   └── ...
│
└── zebra/
    ├── image1.jpg
    └── ...
```

### Dataset Splitting

The dataset is divided using stratified sampling to preserve the class distribution across all subsets.

| Dataset Subset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |
| **Total** | **100%** |

Random Seed: `42`

---

## ⚙️ Technologies & Libraries

The project is implemented using Python and the TensorFlow/Keras deep learning framework.

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| MobileNetV2 | Pretrained CNN architecture |
| NumPy | Numerical operations |
| Pillow (PIL) | Image validation and preprocessing |
| Scikit-learn | Dataset splitting and model evaluation |
| Matplotlib | Training curves and visualization |
| Seaborn | Confusion matrix visualization |
| Google Colab | Cloud-based model training |
| Google Drive | Dataset and model storage |

---

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate to the project directory:

```bash
cd <YOUR_REPOSITORY_NAME>
```

### Step 2: Install Dependencies

```bash
pip install tensorflow numpy pillow scikit-learn matplotlib seaborn
```

### Step 3: Prepare the Dataset

1. Open the [Google Drive Dataset Folder](https://drive.google.com/drive/folders/1SdRlRL4PUU4nPxfkYQYQNeQKAIEO4JkF).
2. Add a shortcut of the shared dataset folder to your Google Drive.
3. Make sure `dataset.zip` is accessible from your My Drive.

### Step 4: Open Google Colab

Open [Google Colab](https://colab.research.google.com/).

1. Select **File → Upload Notebook**.
2. Upload `MobileNetV2_Animal_Classifier_FIXED.ipynb`.
3. Select **Runtime → Change runtime type**.
4. Choose **T4 GPU** (if available).
5. Save the settings.

### Step 5: Run the Notebook

Execute all notebook cells using:

**Runtime → Run all**

Grant Google Drive access when prompted.

The notebook will automatically:
- Mount Google Drive.
- Extract the dataset to `/content/local_dataset`.
- Validate and sanitize the images.
- Split the dataset into training, validation, and testing subsets.
- Calculate class weights.
- Build and train the MobileNetV2 model.
- Perform selective fine-tuning.
- Evaluate the model.
- Save the best-performing model and evaluation outputs.

---

## 📊 Model Evaluation

The trained model is evaluated using multiple performance metrics.

| Metric | Purpose |
|---|---|
| Test Loss | Measures prediction error on unseen test images |
| Test Accuracy | Measures the percentage of correctly classified images |
| Macro F1-Score | Evaluates classification performance equally across all five classes |
| Classification Report | Provides precision, recall, and F1-score for each class |
| Confusion Matrix | Visualizes correct and incorrect class predictions |

### Results Summary

*Update the following table after executing the notebook.*

| Evaluation Metric | Result |
|---|---|
| Test Loss | To be updated |
| Test Accuracy | To be updated |
| Macro F1-Score | To be updated |

### Training Visualization

The notebook generates a combined training visualization containing:

- Training Accuracy
- Validation Accuracy
- Training Loss
- Validation Loss

It also generates a confusion matrix to analyze classification performance across the five animal categories.

---

## 📁 Generated Outputs

After successful execution, the model and evaluation artifacts are saved in:

**Google Colab:**
```text
MyDrive/mobilenetv2_outputs/
```

**Local Environment:**
```text
outputs/mobilenetv2/
```

### Output Files

| File Name | Description |
|---|---|
| `mobilenetv2_phase1_best.keras` | Best checkpoint from Phase 1 |
| `mobilenetv2_phase2_best.keras` | Best checkpoint from Phase 2 |
| `mobilenetv2_animal_classifier.keras` | Final selected classification model |
| `class_names.json` | Ordered mapping of class indices and class names |
| `mobilenetv2_training_curves.png` | Training and validation accuracy/loss curves |
| `mobilenetv2_confusion_matrix.png` | Confusion matrix of test predictions |

---

## 🔍 Inference and Prediction

The final exported model can be used to classify previously unseen animal images.

The model predicts one of the following five categories:

```text
cat
cow
dog
lamb
zebra
```

Example prediction workflow:

1. Load the exported `.keras` model.
2. Load the class mapping from `class_names.json`.
3. Resize the input image to `224 × 224`.
4. Pass the image through the model.
5. Obtain the predicted class using the highest Softmax probability.

The notebook also performs inference checks using images stored in the `examples/` directory.

---

## 🎯 Project Objectives

- Develop an efficient animal image classification system using transfer learning.
- Explore the application of pretrained CNN architectures to small image datasets.
- Reduce overfitting through data augmentation and pretrained feature extraction.
- Improve model adaptation through selective fine-tuning.
- Evaluate classification performance across multiple animal categories.
- Export a reusable deep learning model for future prediction tasks.

---

## 🔮 Future Improvements

- Expand the dataset with additional animal categories.
- Experiment with other pretrained CNN architectures such as EfficientNetB0 and ResNet50.
- Apply hyperparameter optimization to improve classification performance.
- Develop a web-based interface for real-time image classification.
- Deploy the trained model through TensorFlow Serving or a lightweight application.
- Investigate model interpretability using Grad-CAM visualizations.

---

## 👨‍💻 Project Information

**Project Name:** Animal Image Classification Using MobileNetV2

**Deep Learning Approach:** Transfer Learning and Fine-Tuning

**Framework:** TensorFlow / Keras

**Number of Classes:** 5

**Model:** MobileNetV2 (ImageNet Pretrained)

**Programming Language:** Python

---

## 📜 License

This project is intended for educational and research purposes.
