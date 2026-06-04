
import warnings
warnings.filterwarnings("ignore")
import config
import models_trainer

import os
import time
import random
import numpy as np

import tensorflow as tf 
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense



GLOBAL_SEED = 42

os.environ['PYTHONHASHSEED'] = str(GLOBAL_SEED)
random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
tf.random.set_seed(GLOBAL_SEED)


tf.config.experimental.enable_op_determinism()


# LSTM Evaluation Function
def evaluate_lstm_model(name, trained_model, tokenizer, test_spark_df, training_duration, max_len=100):
    pdf_test = test_spark_df.select("text", "label").toPandas()
    
    start_time = time.time()
    test_sequences = tokenizer.texts_to_sequences(pdf_test['text'])
    X_test = pad_sequences(test_sequences, maxlen=max_len)
    y_true = pdf_test['label'].values
    
    probabilities = trained_model.predict(X_test, verbose=0)
    y_pred = (probabilities > 0.5).astype(int).flatten()
    
    models_trainer.get_confusion_matrix(
        name="LSTM",
        y_true=y_true,
        y_pred=y_pred
    )
    end_time = time.time()
    inference_duration = end_time - start_time
    
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    auc = roc_auc_score(y_true, probabilities.flatten())
    
    print("\n" + "="*80)
    print(f"{'Model Name':<20} | {'Accuracy':<10} | {'F1-Score':<10} | {'AUC':<10} | {'Train Time':<12} | {'Inference'}")
    print("-" * 80)
    print(f"{name:<20} | {acc*100:7.2f}% | {f1:10.4f} | {auc:10.4f} | {training_duration:<12.2f} | {inference_duration:<12.2f}s")
    
    return {
        "model": name,
        "accuracy": acc,
        "f1": f1,
        "auc": auc,
        "training_time": training_duration,
        "inference_time": inference_duration
    }

# LSTM Training Function
def train_lstm_model(spark, num_cores=4):
    tf.keras.backend.clear_session()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(num_cores)
        tf.config.threading.set_inter_op_parallelism_threads(num_cores)
    except RuntimeError:
        pass
        
    print(f"{num_cores} CPU Cores.")
    df_final = spark.read.parquet(config.PROCESSED_DATA)
    
    train_data, test_data = df_final.randomSplit([0.8, 0.2], seed=42)

    train_pdf = train_data.select("text", "label").toPandas()

    max_words = 10000
    max_len = 100

    tokenizer = Tokenizer(num_words=max_words)
    tokenizer.fit_on_texts(train_pdf["text"])

    X_train = pad_sequences(tokenizer.texts_to_sequences(train_pdf["text"]),maxlen=max_len)
    y_train = train_pdf["label"].values

    model = Sequential([
        Embedding(max_words, 128, input_length=max_len),
        LSTM(64, dropout=0.2),
        Dense(1, activation="sigmoid")
    ])

    model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])

    start_train = time.time()
    model.fit(X_train,y_train,epochs=1, batch_size=256,validation_split=0.2,verbose=1)
    training_time = time.time() - start_train

    results = evaluate_lstm_model(name=f"LSTM ({num_cores} Cores)",trained_model=model,tokenizer=tokenizer,test_spark_df=test_data,training_duration=training_time,max_len=max_len)

    return results