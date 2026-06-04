from pyspark.ml.feature import Tokenizer, StopWordsRemover
from pyspark.sql import functions as F
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re
def generate_eda_wordclouds(df):
   # Text processing for frequency-based visualization
    print("Preparing data for Frequency-based WordClouds...")
    df_pos = df.filter(F.col("stars") >= 4).sample(withReplacement=False, fraction=0.05, seed=42)
    df_neg = df.filter(F.col("stars") <= 2).sample(withReplacement=False, fraction=0.05, seed=42)

    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")

    pos_cleaned_df = remover.transform(tokenizer.transform(df_pos))
    neg_cleaned_df = remover.transform(tokenizer.transform(df_neg))

    pos_words_list = pos_cleaned_df.select("filtered_words").rdd.flatMap(lambda x: x[0]).collect()
    pos_text_raw = " ".join(pos_words_list)
    pos_text = re.sub(r'[^a-zA-Z\s]', '', pos_text_raw)

    neg_words_list = neg_cleaned_df.select("filtered_words").rdd.flatMap(lambda x: x[0]).collect()
    neg_text_raw = " ".join(neg_words_list)
    neg_text = re.sub(r'[^a-zA-Z\s]', '', neg_text_raw)

   # Plot frequency-based visuals for initial data analysis
    print("Generating Visualizations...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12))

    wc_pos = WordCloud(
        width=800, height=400, 
        background_color='white',
        colormap='Greens', 
        max_words=100,
        contour_width=3,
    ).generate(pos_text)
    
    ax1.imshow(wc_pos, interpolation='bilinear')
    ax1.set_title("Most Frequent Positive Terms", fontsize=24, color='green', fontweight='bold')
    ax1.axis('off')

    wc_neg = WordCloud(
        width=800, height=400, 
        background_color='white',
        colormap='Reds',
        max_words=100,
        contour_width=3, contour_color='firebrick'
    ).generate(neg_text)
    
    ax2.imshow(wc_neg, interpolation='bilinear')
    ax2.set_title("Most Frequent Negative Terms", fontsize=24, color='red', fontweight='bold')
    ax2.axis('off')

    plt.tight_layout()
    plt.show()

   