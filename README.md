# Infant Cry Detection & Classification System

## Project Overview
This project aims to design and develop an Infant Cry Detection and Classification System using audio processing and machine learning techniques. The system analyzes infant crying sounds and classifies them into different need categories such as hunger, pain, discomfort, and sleepiness.

## Dataset Sources
- Baby Chillanto Dataset
- Donate-A-Cry Dataset
- Kaggle Infant Cry Datasets

## Project Objectives
- Collect and preprocess infant cry audio dataset.
- Perform audio cleaning (noise reduction, normalization, segmentation).
- Extract relevant acoustic features (MFCC, Chroma, Spectrogram, ZCR).
- Develop and train ML/DL models for cry classification.
- Evaluate model performance using accuracy, F1-score, recall, precision.
- Create a simple interface for cry prediction.
- Deploy a functional prototype.

## Technical Requirements
- Python, NumPy, Pandas, Librosa, Scikit-Learn, TensorFlow/PyTorch
- Visualization: Matplotlib
- Deployment: Streamlit
- Version Control: GitHub

## Installation
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Run the training script: `python train_cnn.py`
4. Run the app: `streamlit run app.py`

## Usage
Upload a .wav audio file of infant cry, and the system will predict the cry type.

## Model
- CNN model trained on MFCC features
- Classes: belly_pain, burping, cold_hot, discomfort, hungry, lonely, scared, tired

## Project Team
- Intern Developers: Ms. Vidhi Deshmukh, Ms. Tejshree Dixit, Ms. Snehal Nikhate
- Faculty Mentor: Ms. Neeta Choudhary
- Technical Reviewer: Mr. Harsh Magar

## Success Criteria
- ≥ 80% accuracy
- Proper preprocessing and feature extraction
- Working interface with prediction output
- Complete documentation