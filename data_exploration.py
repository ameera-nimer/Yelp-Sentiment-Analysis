from pyspark.sql.functions import col, count, when
from pyspark.sql import functions as F
import visualizations
def eda_analysis(df):
   
    # show dataset size and schema
    print("\n" + "="*30)
    print("Starting Data Exploration")
    print("="*30)

    total_records = df.count()
    print(f"Total Records in Dataset: {total_records:,}")

    print("--- Data Schema ---")
    df.printSchema()
 
    # Check for data integrity and null values
    print("--- Missing Values per Column ---")
    df.select([count(when(col(c).isNull(), c)).alias(c) for c in df.columns]).show()

    if "stars" in df.columns:
        print("--- Class Distribution (Stars) ---")
        df.groupBy("stars").count().orderBy("stars").show()

    print("--- Statistical Summary ---")
    df.select("stars").summary().show()

    # Check the number of duplicated records in the dataset
    distinct_count = df.distinct().count()
    print(f"Duplicates found: {total_records - distinct_count}")

    # Categorize sentiments and filter neutral ratings
    df_filtered = df.filter(F.col("stars") != 3)
    total_after_filter = df_filtered.count()

    eda_df = df_filtered.withColumn(
        "Sentiment_Category",
        F.when(F.col("stars") >= 4, "Positive (>=4)")
         .when(F.col("stars") <= 2, "Negative (<=2)"))
    
    # Calculate class distribution for model balancing
    stats_df = eda_df.groupBy("Sentiment_Category").agg(
        F.count("*").alias("Count"),
        (F.count("*") / total_after_filter * 100).alias("Percentage")
    ).orderBy(F.desc("Count"))

    print("\n--- Class Distribution Statistics ---")
    stats_df.show()

    # Generate EDA word clouds for text data visualization
    visualizations.generate_eda_wordclouds(df)
    
    