# Environmental Sound Classification (ESC-50)

A machine learning mini-project for the **Intelligent Media Systems** course.  
This project compares two approaches for classifying environmental sounds from the **ESC-50 dataset**:

1. A traditional audio-feature pipeline using **MFCC** features.
2. a deep-learning-based pipeline using **pretrained YAMNet embeddings**.

The project includes five-fold cross-validation experiments, external validation testing, and preparation for an academic research report.

---

## Project Overview

Environmental Sound Classification (ESC) is the task of automatically recognizing sounds from the environment, such as dog barks, rain, engine noise, glass breaking, and other everyday sounds.

In this project, two main pipelines were implemented and compared:

### 1. MFCC Pipeline

This pipeline uses traditional audio feature extraction:

- Load audio files
- Extract **Mel-Frequency Cepstral Coefficients (MFCCs)**
- Aggregate features per audio clip
- Train a machine learning classifier
- Evaluate using five-fold cross-validation

### 2. YAMNet Pipeline

This pipeline uses transfer learning with a pretrained audio model:

- Load audio files
- Pass audio through **YAMNet**, a pretrained audio event model
- Extract embedding features
- Train a classifier on top of YAMNet embeddings
- Evaluate using five-fold cross-validation

---

## Dataset

The main dataset used is **ESC-50**.

ESC-50 contains environmental sound recordings organized into 50 classes. The dataset is commonly used for audio classification experiments.

In this project, the dataset is used for:

- Training
- Validation
- Five-fold cross-validation
- Performance comparison between MFCC and YAMNet pipelines

Dataset reference:

```text
ESC-50: Dataset for Environmental Sound Classification
```

---

## Main Results

The main experiments were performed using **five-fold cross-validation**.

| Pipeline | Feature Type | Best Accuracy |
|---|---:|---:|
| MFCC Pipeline | Traditional audio features | **50.60%** |
| YAMNet Pipeline | Pretrained embeddings | **85.30%** |

### Observation

The YAMNet pipeline performs significantly better than the MFCC pipeline. This shows that pretrained audio representations can capture richer sound information compared to handcrafted MFCC features.

---

## Technologies Used

- **Python**: Main programming language
- **TensorFlow / Keras**: Used for YAMNet
- **Librosa**: Used for MFCC feature extraction
- **NumPy**: Numerical processing
- **Pandas**: Data handling
- **Scikit-learn**: Cross-validation and model evaluation
- **PowerShell**: Command-line environment
- **Git / GitHub**: Version control and repository hosting
- **Markdown**: README documentation

---

## Project Structure

```text
environmental_sound_classification/
│
├── data/
│   └── ESC-50/                  # ESC-50 dataset folder
│
├── external_tests/              # External validation batches
│
├── src/                         # Source code
│   ├── train_and_evaluate.py    # Main five-fold experiment script
│   └── external_test.py         # External validation script
│
├── README.md                    # Project documentation
│
└── requirements.txt             # Python dependencies
```

---

## Installation Guide

Follow these steps to set up the project on a local machine.

### 1. Clone the Repository

```powershell
git clone https://github.com/YOUR_USERNAME/environmental_sound_classification.git
```

Then move into the project folder:

```powershell
cd environmental_sound_classification
```

---

### 2. Create a Virtual Environment

It is recommended to use a virtual environment.

```powershell
python -m venv .venv-yamnet
```

---

### 3. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv-yamnet\Scripts\Activate.ps1
```

If PowerShell blocks activation, you may need to allow local scripts:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again:

```powershell
.\.venv-yamnet\Scripts\Activate.ps1
```

---

### 4. Install Dependencies

If a `requirements.txt` file exists, install dependencies using:

```powershell
pip install -r requirements.txt
```

If `requirements.txt` is missing, install the main packages manually:

```powershell
pip install numpy pandas scikit-learn libros tensorflow matplotlib
```

---

## Dataset Setup

Download the **ESC-50** dataset and place it inside the `data/` folder.

The expected structure is:

```text
data/
└── ESC-50/
    └── audio/
```

Make sure the audio files are accessible from the project scripts.

---

## How to Run the Project

### Run Five-Fold Cross-Validation

To run the main experiment and reproduce the MFCC and YAMNet results:

```powershell
python src/train_and_evaluate.py
```

This script should perform the following:

- Load the ESC-50 dataset
- Extract features
- Train classifiers
- Evaluate using five-fold cross-validation
- Print accuracy results

---

### Run External Validation

To test the model using external validation batches:

```powershell
python src/external_test.py
```

This script is used for testing the model on additional external data collected after the main experiments.

---

## External Validation

External validation was performed after the main five-fold experiments.

Current external validation status:

- **Total external batches:** 6
- **Total classified entries:** 31
- **Status:** External data collection is complete
- **Current focus:** Auditing external validation results and preparing the final academic report

The external validation stage helps understand how the model behaves on data outside the main ESC-50 dataset.

---

## Academic Purpose

This project is part of the **Intelligent Media Systems** course.

The purpose of this project is to learn:

- How to conduct an academic machine learning experiment
- How to compare different feature extraction methods
- How to evaluate model performance properly
- How to document experiments clearly
- How to prepare results for a research paper

The current stage focuses on:

- Auditing external validation results
- Writing the final academic report
- Preparing the research paper

---

## Conclusion

The YAMNet-based pipeline achieved the best performance with an accuracy of **85.30%**, while the MFCC-based pipeline achieved **50.60%** under five-fold cross-validation.

This indicates that pretrained audio embeddings from YAMNet provide much stronger representations for environmental sound classification than traditional MFCC features in this experiment.

---

## Author

Jagadiswar Neela 
 Intelligent Media Systems

---

## Last Updated

November 2026