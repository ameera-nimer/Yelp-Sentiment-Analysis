
import os
import config
import findspark
findspark.init()
from pyspark import SparkContext
from pyspark.sql import SparkSession


    
def get_spark_session(cores=config.CORES):

    # Set system environment variables
    os.environ["JAVA_HOME"] = config.JAVA_HOME 
    os.environ["SPARK_HOME"] = config.SPARK_HOME
    os.environ["HADOOP_HOME"] = config.HADOOP_HOME


    os.environ["PATH"] = os.environ["JAVA_HOME"] + r"\bin;" + os.environ["PATH"]
    os.environ["PATH"] = os.environ["HADOOP_HOME"] + r"\bin;" + os.environ["PATH"]
    os.environ["PATH"] = os.environ["SPARK_HOME"] + r"\bin;" + os.environ["PATH"]
    try:
        sc = SparkContext._active_spark_context
        if sc:
            sc.stop()
    except:
        pass

    try: 

        # Define connection and optimization parameters
        master_url = "spark://172.20.10.4:7077" 
        shuffle_partitions = cores * 4

        # Build Spark session 
        spark = SparkSession.builder \
        .master(master_url) \
        .appName("YelpSentimentAnalysis") \
        .config("spark.cores.max", str(cores)) \
        .config("spark.executor.memory", "1500m") \
        .config("spark.driver.memory", "2g") \
        .config("spark.executor.cores", "2") \
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer") \
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions)) \
        .config("spark.local.dir", config.SPARK_TEMP) \
        .getOrCreate()
        
        print(f"\nSpark session initialized with {cores} cores\n")

    except Exception as e:
        print(f"Error: {e}")
    
    return spark


