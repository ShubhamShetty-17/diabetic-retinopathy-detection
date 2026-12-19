# Diabetic Retinopathy Classification with MobileNetV2

A five-class retinal fundus image classification project using **TensorFlow/Keras, transfer learning, and MobileNetV2**. The notebook covers dataset preparation, preprocessing, class-imbalance handling, model training, and evaluation with class-wise metrics, confusion matrices, and one-vs-rest ROC curves.

> **Research / educational prototype only.** This project is not a medical device and must not be used to diagnose diabetic retinopathy, guide treatment, or make patient-care decisions. It has not been clinically validated.

## Project overview

Diabetic retinopathy (DR) is commonly graded into severity categories. This project explores a supervised image-classification workflow that predicts one of five dataset labels from retinal fundus images:

1. No DR
2. Mild
3. Moderate
4. Severe
5. Proliferative

The model uses an ImageNet-pretrained MobileNetV2 convolutional base with a custom classification head.

## Dataset

- **Dataset:** APTOS retinal fundus image dataset (loaded from a Hugging Face Parquet file)
- **Source used in notebook:** `bumbledeep/aptos`
- **Expected columns:** `image` and `label_code`
- **Labels:** integer class IDs `0`–`4`, mapped to the five classes above

The notebook expects access to the dataset source and downloads/reads it at runtime. Dataset availability, schema, and usage terms may change; check the source repository before reuse. The dataset is not included in this GitHub repository.

## Methodology

1. Load the image and label columns from the Parquet dataset.
2. Convert images to RGB and resize them to **224 × 224**.
3. Apply MobileNetV2 `preprocess_input` so pixel values are transformed to the range expected by the pretrained network.
4. Create stratified train, validation, and test splits (70% / 15% / 15%).
5. Apply augmentation only to training data.
6. Calculate class weights to help address class imbalance.
7. Train a MobileNetV2 transfer-learning model with a global average pooling layer, dense layer, dropout, and five-class softmax output.
8. Use early stopping and learning-rate reduction. An optional fine-tuning stage is included in the notebook.
9. Evaluate on the held-out test set using accuracy, precision, recall, F1-score, confusion matrices, and one-vs-rest ROC-AUC.

## Reported results

The uploaded notebook's saved test-run outputs report the following results on a **550-image test split**:

| Metric | Result |
|---|---:|
| Test accuracy | **72.18%** |
| Macro F1-score | **0.543** |
| Weighted F1-score | **0.726** |
| Macro ROC-AUC (one-vs-rest) | **0.8964** |
| Micro ROC-AUC | **0.9375** |

These values describe this particular run and split; they are not a guarantee of performance on other datasets or real-world images. ROC-AUC should be considered together with class-wise precision, recall, F1-score, and the confusion matrix. The model's performance is uneven across classes, so overall accuracy alone is not sufficient.

### Evaluation visualizations

After running the notebook, the following plots are saved under `outputs/`:

- `training_history.png` — training and validation accuracy/loss
- `confusion_matrices.png` — count and row-normalized confusion matrices
- `roc_curves.png` — one-vs-rest ROC curves

If you want to use screenshots captured separately, add them to the `outputs/` folder with the same filenames, or update the image paths below.

![Confusion matrices](outputs/confusion_matrices.png)

![ROC curves](outputs/roc_curves.png)

## Repository structure

```text
diabetic-retinopathy-detection/
├── notebooks/
│   └── diabetic_retinopathy_mobilenetv2.ipynb
├── outputs/
│   ├── training_history.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── evaluation_metrics.json
│   └── class_names.json
├── README.md
├── requirements.txt
└── .gitignore
```

## Run the notebook

**Recommended:** Google Colab with a GPU runtime.

1. Clone or download this repository.
2. Open `notebooks/diabetic_retinopathy_mobilenetv2.ipynb` in Google Colab.
3. Enable a GPU runtime if available.
4. Run the setup cell and then execute the notebook from top to bottom.
5. Confirm that the dataset loads and that the expected `image` and `label_code` columns are present.
6. Review the final test metrics and generated plots.
7. Download the `outputs/` folder from the runtime and commit the generated plots and JSON metrics to this repository.

The notebook includes a commented installation command for the required packages. A local environment with compatible TensorFlow, Python, and dataset dependencies can also be used.

## Tech stack

- Python
- TensorFlow / Keras
- MobileNetV2 (ImageNet transfer learning)
- NumPy and Pandas
- scikit-learn
- Matplotlib and Seaborn
- Pillow
- Hugging Face dataset access through Parquet / `fsspec`

## Limitations and future improvements

- The class distribution is imbalanced, and minority classes have fewer examples.
- Performance may vary with dataset version, train/test split, random seed, preprocessing, and training environment.
- Evaluation is limited to a single dataset split; there is no independent external validation.
- No probability calibration or clinical validation has been performed.
- Image-quality variation and dataset-specific bias may affect generalization.

Potential next steps include evaluating on an independent dataset, testing calibration, comparing alternative architectures and imbalance strategies, and documenting per-class error patterns.

## Disclaimer

This repository is intended for learning and experimentation in computer vision and transfer learning. Predictions are not medical advice. Do not use this model for screening, diagnosis, treatment decisions, or patient management.

## Author

**Shubham Shetty**  
GitHub: [@ShubhamShetty-17](https://github.com/ShubhamShetty-17)
