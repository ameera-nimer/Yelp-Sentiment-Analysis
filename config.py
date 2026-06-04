import os

# System environment paths 
JAVA_HOME = r"C:\Program Files\Java\jdk-17"
SPARK_HOME = r"C:\spark"
HADOOP_HOME = r"C:\spark\hadoop"


# Main project directory
BASE_DIR = r"D:\Advanced Algorithms Final Project\runs"

# Raw and processed data locations
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "yelp_academic_dataset_review.json")
PROCESSED_DATA = os.path.join(BASE_DIR, "data", "processed")

# Feature engineering storage 
FEATURES_PATH = os.path.join(BASE_DIR, "features")
FEATURES_TRAIN_TFIDF_PATH = os.path.join(FEATURES_PATH, "train_tfidf")
FEATURES_TEST_TFIDF_PATH = os.path.join(FEATURES_PATH,"test_tfidf")
FEATURES_TEST_NB_PATH = os.path.join(FEATURES_PATH,  "test_nb")
FEATURES_TRAIN_NB_PATH = os.path.join(FEATURES_PATH, "train_nb")

# Saved best models directory
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
LR_MODEL_PATH = os.path.join(MODELS_DIR, "best_lr_model")
NB_MODEL_PATH = os.path.join(MODELS_DIR, "best_nb_model")
SVM_MODEL_PATH = os.path.join(MODELS_DIR, "best_svm_model")

# Deep Learning models 

# Spark temporary storage and core allocation
SPARK_TEMP = os.path.join(BASE_DIR, "spark_temp")
CORES = 4

# Initialize required project folders
directories = [
    os.path.join(BASE_DIR, "data", "raw"),
    os.path.join(BASE_DIR, "data", "processed"),
    FEATURES_TRAIN_TFIDF_PATH,
    FEATURES_TEST_TFIDF_PATH,
    FEATURES_TEST_NB_PATH,
    FEATURES_TRAIN_NB_PATH,
    LR_MODEL_PATH,
    NB_MODEL_PATH,
    SVM_MODEL_PATH,
    SPARK_TEMP
]

for folder in directories:
    if not os.path.exists(folder):
        os.makedirs(folder)
        print(f"Created: {folder}")