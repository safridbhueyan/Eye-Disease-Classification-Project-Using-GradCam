# Eye Disease Classification using EfficientNetB0

This project is a deep learning-based eye disease classification system that detects four retinal image classes:

- Normal
- Cataract
- Diabetic Retinopathy
- Glaucoma

It uses transfer learning with **EfficientNetB0** and is designed to run in **Google Colab**.

## Project Highlights

- Dataset downloaded using `kagglehub`
- Exploratory Data Analysis (EDA)
- Image preprocessing and augmentation
- EfficientNetB0 transfer learning
- EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint
- Training and validation plots
- Confusion Matrix
- Classification Report
- ROC Curve
- Grad-CAM visualization
- Prediction on custom images
- Model saving in `.keras` format
- Optional TensorFlow Lite export

## Dataset

The dataset used in this project is:

`gunavenkatdoddi/eye-diseases-classification`

It contains retinal images for the following classes:

- Normal
- Cataract
- Diabetic Retinopathy
- Glaucoma

## Folder Structure

```text
Eye_Disease_Classification/
├── Eye_Disease_Classification.ipynb
├── ML_Project_Report.docx
├── README.md
├── models/
│   ├── best_eye_disease_model.keras
│   └── eye_disease_classifier.tflite
├── outputs/
│   ├── accuracy_loss.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── classification_report.txt
│   ├── training_history.csv
│   └── gradcam_samples.png
└── data/
```

## Requirements

Install the following packages:

```bash
pip install kagglehub tensorflow matplotlib seaborn scikit-learn pandas numpy
```

## How to Run in Google Colab

1. Open `Eye_Disease_Classification.ipynb` in Google Colab.
2. Run the installation cell.
3. Run all notebook cells from top to bottom.
4. Wait for the dataset to download through `kagglehub`.
5. Train the model.
6. View evaluation results and saved outputs in the `outputs/` folder.
7. Download the trained model from the `models/` folder.

## Model Architecture

- Base model: **EfficientNetB0**
- Input size: `224 x 224`
- Transfer learning from ImageNet weights
- Custom classification head:
  - GlobalAveragePooling2D
  - Dropout
  - Dense hidden layer
  - Softmax output layer

## Training Strategy

The model is trained using:

- Adam optimizer
- Sparse categorical cross-entropy loss
- EarlyStopping
- ReduceLROnPlateau
- ModelCheckpoint

## Evaluation Metrics

The project evaluates performance using:

- Accuracy
- Loss
- Confusion Matrix
- Classification Report
- ROC Curve
- Grad-CAM visual explanation

## Custom Prediction

You can test the model on a custom retinal image using the prediction function in the notebook. The model will output:

- Predicted class
- Confidence score

## Expected Output Files

After running the notebook, the following files will be generated:

- `models/best_eye_disease_model.keras`
- `models/eye_disease_classifier.tflite`
- `outputs/accuracy_loss.png`
- `outputs/confusion_matrix.png`
- `outputs/roc_curve.png`
- `outputs/classification_report.txt`
- `outputs/training_history.csv`

## Notes

- This project is intended for educational and research purposes.
- For real medical diagnosis, a trained clinician should always be consulted.
- You can update the report placeholders after training with your final metrics.

## Author

Safrid Bhuiyan
