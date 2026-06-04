import time
import config
from pyspark.sql.functions import col
from pyspark.ml.classification import LogisticRegression, NaiveBayes, LinearSVC, LogisticRegressionModel, NaiveBayesModel, LinearSVCModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from sklearn.metrics import confusion_matrix

def tuning_best_models(spark):
    train_tfidf, test_tfidf, train_nb, test_nb= read_nlp_features(spark)
    print("Tuning...")
    best_models = {}
    tuning_times = {}
    fraction = 0.2 

    train_tfidf_sample = train_tfidf.sample(False, fraction, seed=42)
    test_tfidf_sample = test_tfidf.sample(False, fraction, seed=42)
    train_nb_sample = train_nb.sample(False, fraction, seed=42)
    test_nb_sample = test_nb.sample(False, fraction, seed=42)

    # Define ML models
    lr = LogisticRegression(featuresCol="features", labelCol="label", weightCol="weight")
    nb = NaiveBayes(featuresCol="rawFeatures", labelCol="label") 
    svm = LinearSVC(featuresCol="features", labelCol="label", weightCol="weight")

    evaluator_f1 = MulticlassClassificationEvaluator(labelCol="label", metricName="f1")
   
    # Hyperparameter grids for tuning
    models_to_tune = [
        ("Logistic Regression", lr, train_tfidf_sample, test_tfidf_sample,ParamGridBuilder().addGrid(lr.regParam, [0.01, 0.001]).addGrid(lr.elasticNetParam, [0.0, 0.5]).build()),
        ("Naive Bayes", nb, train_nb_sample, test_nb_sample, ParamGridBuilder().addGrid(nb.smoothing, [0.1, 1.0]).build()),
        ("Linear SVM", svm, train_tfidf_sample, test_tfidf_sample,ParamGridBuilder().addGrid(svm.regParam, [0.01, 0.001]).addGrid(svm.maxIter, [10, 20]).build())
    ] 

    # Cross-validation training loop
    for name_for_eval, model, train_data, test_data, grid in models_to_tune:
        start_time = time.time()
        cv = CrossValidator(
            estimator=model,
            estimatorParamMaps=grid,
            evaluator=evaluator_f1,
            numFolds=3,
            parallelism=2 
        )
        cvModel = cv.fit(train_data)
        end_time = time.time()
        tuning_duration = end_time - start_time
        tuning_times[name_for_eval] = tuning_duration
        best_models[name_for_eval] = cvModel

        best_model = cvModel.bestModel

        # Save best models
        if "Logistic Regression" in name_for_eval:
            print(f"RegParam : {best_model.getRegParam()}")
            print(f"ElasticNetParam: {best_model.getElasticNetParam()}")
            print(f"MaxIter : {best_model.getMaxIter()}")
            best_model.write().overwrite().save(config.LR_MODEL_PATH)
            print("Logistic Regression Saved Successfully")
        elif "Naive Bayes" in name_for_eval:
            print(f"Smoothing : {best_model.getSmoothing()}")
            best_model.write().overwrite().save(config.NB_MODEL_PATH)
            print("Naive Bayes Saved Successfully")

        elif "Linear SVM" in name_for_eval:
            print(f"RegParam: {best_model.getRegParam()}")
            print(f"MaxIter : {best_model.getMaxIter()}")
            best_model.write().overwrite().save(config.SVM_MODEL_PATH)
            print("Linear SVM Saved Successfully")
    
    # Print tuning time comparison
    print("\n" + "="*40)
    print(f"{'Model Name':<25} | {'Tuning Time (Sec)':<15}")
    print("-" * 40)
    for model_name, t_time in tuning_times.items():
        print(f"{model_name:<25} | {t_time:<15.2f}")
    print("="*40 + "\n")
        
        
    return best_models, tuning_times

# Load saved best models
def get_best_models():
    lr_best = LogisticRegressionModel.load(config.LR_MODEL_PATH)
    nb_best = NaiveBayesModel.load(config.NB_MODEL_PATH)
    svm_best = LinearSVCModel.load(config.SVM_MODEL_PATH)
    return lr_best , nb_best, svm_best

# Train final models and evaluate performance
def train_models(spark):
    train_tfidf, test_tfidf, train_nb, test_nb= read_nlp_features(spark)
    lr_best , nb_best, svm_best = get_best_models()
    
    lr = LogisticRegression(labelCol="label", featuresCol="features", weightCol="weight", maxIter=lr_best.getMaxIter(), regParam=lr_best.getRegParam(), elasticNetParam=lr_best.getElasticNetParam())
    nb = NaiveBayes(labelCol="label", featuresCol="rawFeatures", smoothing=nb_best.getSmoothing())
    svm = LinearSVC(featuresCol="features", weightCol="weight", labelCol="label", maxIter=svm_best.getMaxIter(), regParam=svm_best.getRegParam())
    models = [
        ("Logistic Regression", lr, train_tfidf, test_tfidf),
        ("Naive Bayes", nb, train_nb, test_nb),
        ("Linear SVM", svm, train_tfidf, test_tfidf)
    ]

    print("📊 Results ...")
    print("="*110)
    print(f"{'Model':<20} | {'Acc (%)':<8} | {'F1-Score':<10} | {'AUC':<10} | {'Total Training Time (sec)':<12} | {'Inference Time (sec)':<12}")
    print("-" * 110)
    for name, model, train_data, test_data in models:
        start_time = time.time()
        trained_model = model.fit(train_data)  
        end_time = time.time()
        training_duration = end_time - start_time
        
        evaluate_model(name, trained_model, test_data, training_duration)

# Model evaluation metrics
def evaluate_model( name,trained_model,test_df,training_duration):
        start_time = time.time()
        predictions = trained_model.transform(test_df)
        end_time = time.time()
        inference_duration = end_time - start_time
        evaluator = MulticlassClassificationEvaluator(labelCol="label")
        acc = evaluator.evaluate(predictions, {evaluator.metricName: "accuracy"})
        pre = evaluator.evaluate(predictions, {evaluator.metricName: "weightedPrecision"})
        rec = evaluator.evaluate(predictions, {evaluator.metricName: "weightedRecall"})
        f1  = evaluator.evaluate(predictions, {evaluator.metricName: "f1"})
        if name == "Linear SVM":
            evaluator_auc = BinaryClassificationEvaluator(
                labelCol="label",
                rawPredictionCol="rawPrediction",
                metricName="areaUnderROC"
            )
        else:
            evaluator_auc = BinaryClassificationEvaluator(
                labelCol="label",
                rawPredictionCol="probability",
                metricName="areaUnderROC"
            )

        auc = evaluator_auc.evaluate(predictions)

        print(f"{name:<20} | {acc*100:7.2f}% | {f1:10.4f} | {auc:10.4f} | {training_duration:<12.2f} | {inference_duration:<12.2f}s")

# Save processed NLP feature datasets as Parquet files
def save_nlp_features(train_tfidf , test_tfidf, train_nb, test_nb):
    try:
        print("Saving NLP features ...")
        train_tfidf.select("label", "features", "weight").repartition(8).write.mode("overwrite").parquet(config.FEATURES_TRAIN_TFIDF_PATH)
        test_tfidf.select("label", "features", "weight").repartition(8).write.mode("overwrite").parquet(config.FEATURES_TEST_TFIDF_PATH)
        
        train_nb.select("label", "rawFeatures").repartition(8).write.mode("overwrite").parquet(config.FEATURES_TRAIN_NB_PATH)
        test_nb.select("label", "rawFeatures").repartition(8).write.mode("overwrite").parquet(config.FEATURES_TEST_NB_PATH)

        print("Saved successfully!")

    except Exception as e:
        print(f"Error saving NLP features: {e}")

# Load NLP feature datasets from Parquet files
def read_nlp_features(spark):
    train_tfidf = spark.read.parquet(config.FEATURES_TRAIN_TFIDF_PATH)     
    test_tfidf = spark.read.parquet(config.FEATURES_TEST_TFIDF_PATH)     
    train_nb = spark.read.parquet(config.FEATURES_TRAIN_NB_PATH)     
    test_nb = spark.read.parquet(config.FEATURES_TEST_NB_PATH)     
    return train_tfidf, test_tfidf, train_nb, test_nb



# Confusion matrix calculation
def get_confusion_matrix(name,model=None,test_data=None,y_true=None,y_pred=None):

    #Spark ML Models
    if model is not None and test_data is not None:

        preds = model.transform(test_data)

        tp = preds.filter(
            (col("prediction") == 1.0) &
            (col("label") == 1.0)
        ).count()

        tn = preds.filter(
            (col("prediction") == 0.0) &
            (col("label") == 0.0)
        ).count()

        fp = preds.filter(
            (col("prediction") == 1.0) &
            (col("label") == 0.0)
        ).count()

        fn = preds.filter(
            (col("prediction") == 0.0) &
            (col("label") == 1.0)
        ).count()

    # LSTM / Deep Learning
    else:

        cm = confusion_matrix(y_true, y_pred)

        tn, fp, fn, tp = cm.ravel()

    print(
        f"{name:<20} | "
        f"TP: {tp:<6} | "
        f"TN: {tn:<6} | "
        f"FP: {fp:<6} | "
        f"FN: {fn:<6}"
    )
