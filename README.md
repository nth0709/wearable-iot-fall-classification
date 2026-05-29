# Wearable and IoT Sensor-based Multi-class Activity Classification for Elderly Fall Detection

고령자 낙상 탐지를 위한 웨어러블 및 IoT 센서 기반 다중 행동 분류 모델 비교 연구

## Project Overview

This repository contains a machine learning term project for comparing classical machine learning models on wearable and IoT sensor-based activity classification for elderly fall detection.

The project was originally explored as a Fall/Non-Fall binary classification task. However, the binary task was too easy and did not provide enough meaningful model comparison or error analysis. The final experiment therefore uses the original 10 labels as a 10-class classification problem.

## Problem Definition

The task is to classify each sensor sample into one of 10 activity or fall-type classes using wearable and IoT sensor features. Unlike binary fall detection, this setting requires the model to distinguish between fall directions, fall styles, and activities of daily living.

## Dataset

- Name: Elderly Fall Detection IoT Dataset
- Source: Kaggle
- Dataset link: [ziya07/elderly-fall-detection-iot-dataset](https://www.kaggle.com/datasets/ziya07/elderly-fall-detection-iot-dataset)
- License shown on Kaggle: CC0: Public Domain

The raw dataset is not included in this repository. Do not commit `kaggle.json`, Kaggle API tokens, or raw CSV files.

## Classes

1. `fall_backward`
2. `fall_forward`
3. `fall_side_left`
4. `fall_side_right`
5. `fall_slump`
6. `bend`
7. `lie_down`
8. `sit`
9. `stand`
10. `walk`

## Input Features

The model uses the following sensor features:

- `accel_x`
- `accel_y`
- `accel_z`
- `gyro_x`
- `gyro_y`
- `gyro_z`
- `pitch`
- `roll`
- `yaw`
- `floor_vibration`
- `room_occupancy`
- `pressure_mat`

The following columns are removed from the model input:

- `label`: target variable
- `sequence_id`: may leak sequence identity
- `timestep`: may make the model depend on sequence position instead of sensor patterns

## Models

Five models are compared:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- HistGradientBoosting

Validation Macro F1-score is used for hyperparameter tuning and model selection. The final test set is used only for final evaluation.

## Evaluation Metrics

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Confusion Matrix

## Main Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| HistGradientBoosting | 0.4938 | 0.4799 | 0.4610 | 0.4571 | 0.4839 |
| Random Forest | 0.4810 | 0.4763 | 0.4484 | 0.4437 | 0.4695 |
| Decision Tree | 0.4856 | 0.4958 | 0.4519 | 0.4377 | 0.4648 |
| Logistic Regression | 0.4322 | 0.4136 | 0.4196 | 0.3957 | 0.4122 |
| Dummy Classifier | 0.1200 | 0.0120 | 0.1000 | 0.0214 | 0.0257 |

The best model in the final experiment was HistGradientBoosting. `bend` and `walk` were classified relatively well, while fall types such as `fall_backward`, `fall_forward`, `fall_side_left`, `fall_side_right`, and `fall_slump` were often confused with each other. This suggests that fall types share similar sensor patterns such as rapid posture change, rotation, and acceleration.

Random Forest feature importance showed `pitch` and `roll` as highly important features, indicating that posture and orientation information are useful for classifying fall types and daily activities.

## Repository Structure

```text
README.md
requirements.txt
.gitignore
notebooks/
    fall_detection_10class.ipynb
src/
    run_experiment.py
results/
    test_results.csv
    validation_results.csv
    figures/
        multiclass_model_performance.png
        multiclass_confusion_matrix.png
        rf_feature_importance.png
```

## How to Reproduce

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset using the Kaggle API:

```bash
kaggle datasets download -d ziya07/elderly-fall-detection-iot-dataset --unzip -p data/
```

Alternatively, manually download the dataset from:

[https://www.kaggle.com/datasets/ziya07/elderly-fall-detection-iot-dataset](https://www.kaggle.com/datasets/ziya07/elderly-fall-detection-iot-dataset)

Then run either the notebook:

```bash
jupyter notebook notebooks/fall_detection_10class.ipynb
```

Or run the reproducible script:

```bash
python src/run_experiment.py
```

The script searches for CSV files under `data/`, trains the five models, tunes hyperparameters using validation Macro F1-score, evaluates on the test set, and saves result tables and figures under `results/`.

## Notes

- The split is sequence-level when `sequence_id` is available, so samples from the same sequence do not appear in both train and test.
- Train/validation/test split is 60%/20%/20%.
- The validation set is used for hyperparameter tuning and model selection.
- The test set is used only for final evaluation.
- Raw data files, Kaggle credentials, and report PDFs are intentionally excluded from the repository.
