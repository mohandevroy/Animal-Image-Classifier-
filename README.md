Animal Image Classification using HOG + SVM

A classical machine learning project that classifies animal images into 5 classes — cat, cow, dog, lamb, zebra — using Histogram of Oriented Gradients (HOG) features and a Support Vector Machine (SVM) classifier.

Overview

Instead of using deep learning, this project shows how far a traditional computer vision pipeline can go:

Load images from class-wise folders
Resize to 128x128 and convert to grayscale
Extract HOG features
Train a linear SVM
Evaluate with a classification report and confusion matrix
Dataset

The dataset is expected in the following folder structure:

dataset/
├── cat/
├── cow/
├── dog/
├── lamb/
└── zebra/

Each subfolder contains images of that class. Total test set size is 107 images (20% of the data, stratified split).

Pipeline
Step	Details
Image size	128 x 128
Color	Converted to grayscale
Feature extractor	HOG (pixels_per_cell=(8, 8), cells_per_block=(2, 2))
Model	SVC(kernel='linear')
Train/Test split	80% / 20%, random_state=42, stratified
Requirements
Python 3.8+
numpy
pandas
opencv-python
scikit-image
scikit-learn
matplotlib
seaborn

Install them with:

bash
pip install numpy pandas opencv-python scikit-image scikit-learn matplotlib seaborn
Usage
Clone the repository:
bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
Put your images in the dataset/ folder as shown above.
Open and run the notebook:
bash
jupyter notebook SVM.ipynb

Or upload it to Google Colab and run all cells.

Results

Overall accuracy: 54.2%

Class	Precision	Recall	F1-score	Support
cat	0.61	0.50	0.55	22
cow	0.33	0.25	0.29	20
dog	0.58	0.67	0.62	21
lamb	0.50	0.73	0.59	22
zebra	0.67	0.55	0.60	22

Macro average F1-score: 0.53

A confusion matrix heatmap is also generated at the end of the notebook.

Observations
Zebra and dog are classified relatively better, while cow is the hardest class for this model.
HOG captures edge and shape information only (on grayscale), so it struggles when animals look alike in shape or when backgrounds vary.
Possible Improvements
Try an RBF kernel and tune C / gamma with GridSearchCV
Add color features (e.g., color histograms) alongside HOG
Use data augmentation to increase dataset size
Standardize features with StandardScaler or reduce dimensions with PCA
Compare with a CNN or transfer learning (e.g., ResNet, MobileNet)

├── dataset/       # Image dataset (class-wise folders)
└── README.md
