from pyspark.sql.functions import col, when, trim, length, lower, regexp_replace
from pyspark.sql.types import StructType, StructField, StringType, DoubleType
import config

def process_data(spark):
    # Define schema and load subset
    schema = StructType([
        StructField("stars", DoubleType(), True),
        StructField("text", StringType(), True),
    ])
    df = spark.read.json(config.RAW_DATA_PATH, schema=schema).limit(500000)
    
    # Data cleaning and sentiment labeling
    df_clean = df.filter(col("text").isNotNull()) \
        .withColumn("text", trim(col("text"))) \
        .withColumn("label", when(col("stars") >= 4.0, 1.0).when(col("stars") <= 2.0, 0.0).otherwise(None)) \
        .filter(col("label").isNotNull()) \
        .withColumn("text", regexp_replace(col("text"), r"[^a-zA-Z]", " ")) \
        .withColumn("text", lower(col("text")))
    
    # Compute class weights for dataset balancing
    total = df_clean.count()
    counts = df_clean.groupBy("label").count().collect()
    weights = {row['label']: total / (2.0 * row['count']) for row in counts}
    
    # Assign weights and save to optimized Parquet format
    df_final = df_clean.withColumn("weight", when(col("label") == 1.0, weights[1.0]).otherwise(weights[0.0]))
    df_final.write.mode("overwrite").parquet(config.PROCESSED_DATA)
    print("Data preprocessing completed successfully")