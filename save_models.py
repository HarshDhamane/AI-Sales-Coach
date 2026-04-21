"""
Script to save trained models from notebook for production use
Run this after training in the notebook
"""
import os
import joblib
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sklearn.preprocessing import LabelEncoder

# Note: This script assumes the models are already trained in the notebook
# You need to run the notebook cells first to train the models

print("⚠️ Make sure you've run the training cells in the notebook first!")
print("\nTo save models:")
print("1. Run all cells in Untitled-4.ipynb up to the model training")
print("2. Then run this script in the terminal: python save_models.py")
print("\nModels will be saved for use in the Streamlit app.")
