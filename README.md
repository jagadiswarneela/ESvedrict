# Environmental Sound Classification (ESC-50)

A machine learning mini-project for the **Intelligent Media Systems** course, comparing traditional audio feature extraction (MFCC) against pretrained deep learning features (YAMNet) for environmental sound classification.

##  Project Overview
This project evaluates and compares two different pipelines for classifying environmental sounds using the ESC-50 dataset:
1. **MFCC Pipeline**: Traditional Mel-Frequency Cepstral Coefficients with a custom classifier.
2. **YAMNet Pipeline**: Pretrained YAMNet embeddings fed into a classifier.

##  Key Results (5-Fold Cross-Validation)
- **Best MFCC Pipeline Accuracy**: 50.60%
- **Best YAMNet Pipeline Accuracy**: 85.30%

*Conclusion: Pretrained YAMNet features significantly outperform traditional MFCC features for this task.*

##  Project Structure
    environmental_sound_classification/
    ├── .venv-yamnet/          # Virtual environment
    ├── data/                  # Dataset files (ESC-50)
    ├── external_tests/        # 6 batches of external validation data (31 classified entries)
    ├── src/                   # Source code for training, evaluation, and external testing
    ├── README.md              # This file
    └── requirements.txt       # Python dependencies

##  Setup & Installation

1. **Navigate to the project directory**:
   cd E:\environmental_sound_classification

2. **Activate the virtual environment**:
   .venv-yamnet\Scripts\Activate.ps1

3. **Install dependencies** (if not already installed):
   pip install -r requirements.txt

##  Usage

- **Run 5-Fold Cross-Validation**: Execute the main training/evaluation script to reproduce the accuracy results.
  python src/train_and_evaluate.py
  *(Note: Replace train_and_evaluate.py with your actual script name if different)*

- **Run External Validation**: Test the model on the 6 external batches.
  python src/external_test.py

##  External Validation Status
- **Total Batches**: 6
- **Classified Entries**: 31
- **Status**: Data collection complete. Currently auditing external validation results for the final academic report.

##  Academic Context
This project serves as the foundation for a final academic research paper for the **Intelligent Media Systems** course. The focus is on rigorous evaluation, reproducibility, and academic writing.

##  Author
Jagadiswar Neela  
 Intelligent Media Systems

---
*Last updated: November 2026*
