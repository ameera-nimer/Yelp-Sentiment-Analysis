# A Comparative Study and Analysis of Machine Learning Models for Large-Scale Sentiment Classification on the Yelp Dataset
An advanced comparative analysis of multiple sentiment classification models, including traditional machine learning models (Naive Bayes, Logistic Regression, and Linear Support Vector Machine), a deep learning model (LSTM), and a transformer-based model (DistilBERT).

## Development Environment & Core Libraries
- **Language:** Python 3.11
- **Big Data Framework:** Apache Spark
- **Deep Learning:** TensorFlow / Keras (LSTM)
- **Transformers:** Hugging Face (DistilBERT)
- **Environment:** VS Code (Local Multi-Core) & Google Colab (GPU Acceleration)

## Project Structure
- `main.ipynb`: The main file to run the project and show final results.
- `config.py`: Central place for file paths and system constants.
- `data_exploration.py`: Basic statistics and initial analysis of the dataset.
- `spark_setup.py`: Spark session configuration and system settings.
- `preprocessing.py`: Cleaning and preparing the raw data.
- `feature_engineering.py`: Converting text into numerical features (TF-IDF & N-grams).
- `models_trainer.py`: Training the classifiers and calculating accuracy.
- `lstm_model.py`: Building and training the Deep Learning model using LSTM network.
- `transformer_model.ipynb`: Fine-tuning the DistilBERT Transformer model using Google Colab.
- `visualizations.py`: Generating visual data insights.

## Getting Started
To run this project:
1. Download the Yelp dataset.
2. Place the JSON file in `runs/data/raw`.
3. Run the scripts to generate features and models.
