# CCTV Video Anomaly Detection Using ResNet50 and LSTM

## 1. Project Overview

CCTV cameras are widely used in public places, buildings, and other places to improve the safety. However manually monitoring many CCTV cameras at a time is difficult and time consuming. Important event may miss out when people have to watch video footage continuously.
The main purpose of this project is developing a video anomaly approach that can classify CCTV video footage into two classes:
- **Normal:** : These videos contain normal activities
- **Anomaly:** These videos contain anomalies activities

This project uses the UCF-crime dataset and applies deep learning techniques such as CNN and LSTM to extract visual features from videos and classify videos into two categories
A pretrained ResNet50 model is used for feature extraction, while an LSTM model is trained to learn temporal pattern from extracted visual features, also Logistic Regression implemented as bassline model for comparison

## 2. Project Objectives
The main objectives are:
- Exploring and understanding the UCF-Crime dataset.
- Download and extract frames from normal and anomalous videos.
- Extract visual features from sampled video frames using a pre-trained ResNet50 model.
- Training, validation, and testing datasets preparation
- Develop an LSTM-based classification model
- Implement Logistic Regression as a baseline model.
- Evaluate and compare the models using suitable performance metrics.

## 3. Dataset

The project uses the **UCF-Crime dataset**, a large-scale dataset containing real-world surveillance videos with normal activities and anomalous activities.

Dataset source:

[UCF-Crime Dataset on Hugging Face](https://huggingface.co/datasets/jinmang2/ucf_crime)

The dataset is used to prepare normal and anomalous video samples for the classification task.

**Note:** The original dataset is not included in this repository because of its too large in size. The dataset must be downloaded separately as dataset divided into separate zip files

## 4. Project Workflow

The implementation follows these main steps:

1. Dataset exploration
2. Video preprocessing
3. Feature extraction from selected frames using ResNet50
4. Feature dataset preparation
5. LSTM model training
6. Model evaluation and comparison




### Feature Extraction

A pre-trained ResNet50 model is used to extract features from video frames.

For each video:

- 16 frames are uniformly selected.
- Each selected frame is passed through the pre-trained ResNet50 model.
- The final classification layer is removed to obtain visual feature representations.
- Each frame produces a 2,048-dimensional feature vector.

Therefore, the extracted feature representation for each video has the shape:

`(16, 2048)`

The extracted features are saved as NumPy files in Google Drive for later use.

## 5. Project Notebooks

The project contains six Jupiter notebooks.

| Notebook | Description |
|---|---|
| `01_data_exploration.ipynb` | Explores the UCF-Crime dataset and examines its structure and video categories. |
| `02_video_preprocessing.ipynb` | Processes anomalous videos, extracts frames and extracts frame-level features using ResNet50. |
| `03_normal_video_processing.ipynb` | Processes normal ,extracts and extracts their features. |
| `feature_dataset_verification_and_preparation.ipynb` | Verifies the extracted features and prepares the datasets for model training and evaluation by dividing dataset into 3 parts. |
| `05_lstm_model_training.ipynb` | Implements and trains the LSTM model using the prepared video features and  Python libraries. |
| `06_model_comparison.ipynb` | Evaluates and compares the LSTM and Logistic Regression models. |

## 6. Technologies and Tools

The following technologies and libraries are used in this project:

- **Python** – Main programming language.
- **Jupyter Notebook / Google Colab** – Development environment.
- **PyTorch** – Deep learning model implementation and training.
- **Torchvision** – Pre-trained ResNet50 model and image preprocessing.
- **Scikit-learn** – Logistic Regression and model evaluation.
- **NumPy** – Numerical operations and feature storage.
- **Pandas** – Dataset and metadata handling.
- **Matplotlib and Seaborn** – Data visualisation.
- **Hugging Face Hub** – Dataset file access.



## 7. Model Development

### ResNet50 Feature Extraction

ResNet50 is a pre-trained CNN used to extract visual features from selected 16 video frames.

The final classification layer is removed so that the model can generate feature representations instead of  class predictions of ImageNet dataset.

### LSTM Classification

Long Short-Term Memory (LSTM) is a type of RNN, designed to learn patterns from sequential data.

In this project, the LSTM model is used to learn from the extracted visual frame features and classify those videos as normal or anomalous.

### Logistic Regression

Logistic Regression is implemented as a baseline classification model.

It provides a reference point for comparing the performance of the LSTM-based approach.

## 8. Model Evaluation

The models are evaluated using the following performance metrics:

- **Accuracy:** Measures the overall proportion of correct predictions.
- **Precision:** Measures how many predicted positive cases are actually positive.
- **Recall:** Measures how many actual positive cases are correctly identified.
- **F1-score:** Represents the balance between precision and recall.
- **Confusion Matrix:** Shows the correct and incorrect predictions for each class.

These metrics help assess how effectively the models distinguish normal videos from anomalous videos.

## 9. How to Run the Project

The notebooks were developed using Python in Google Colab environment.

### Step 1: Clone the Repository

```bash
git clone https://github.com/asirabm/cctv-video-anomaly-detection.git
cd cctv-video-anomaly-detection
```

### Step 2: Open Google Colab

Open [Google Colab](https://colab.research.google.com/) and upload the project notebooks.

### Step 3: Configure Google Drive

Some notebooks use Google Drive to store downloaded videos, extracted features, and trained models.

Mount Google Drive when prompted by the notebooks.

### Step 4: Download the Dataset

Run the dataset download and extraction sections in the relevant preprocessing notebooks.

### Step 5: Run the Notebooks in Order

Run the notebooks in the following order:

1. `01_data_exploration.ipynb`
2. `02_video_preprocessing.ipynb`
3. `03_normal_video_processing.ipynb`
4. `feature_dataset_verification_and_preparation.ipynb`
5. `05_lstm_model_training.ipynb`
6. `06_model_comparison.ipynb`

Make sure the required feature files are generated before moving to the model training and comparison notebooks.

## 10. Limitations

- Feature extraction and model training require computational resources.
- The model's performance depends on the dataset, preprocessing steps, and training configuration.
- Further improvements are required before using the approach in a real-world CCTV monitoring environment.

## 11. Future Improvements

Possible future improvements include:

- Testing the approach with additional surveillance datasets.
- Improving feature extraction with increasing the number of the sample frames
- Evaluating the model on longer video sequences.
-implementing dropout and attention based LSTM models
- Developing a real-time CCTV video monitoring application.
- Improving detection performance and reducing false alarms.

## 12. Author

**A. B. M. Asir**

---

**Project:** CCTV Video Anomaly Detection Using ResNet50 and LSTM
