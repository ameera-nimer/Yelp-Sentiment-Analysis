from pyspark.ml.feature import Tokenizer, StopWordsRemover, NGram, HashingTF, IDF, VectorAssembler
from pyspark.ml import Pipeline

def get_pipelines():
    # Tokenization and stopwords removal for text cleaning
    tokenizer = Tokenizer(inputCol="text", outputCol="words")
    remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")

    # Generate bi-grams and tri-grams for capturing word context
    ngram_2 = NGram(n=2, inputCol="filtered_words", outputCol="bigrams")
    ngram_3 = NGram(n=3, inputCol="filtered_words", outputCol="trigrams")
    
    # Convert text features into numerical vectors using HashingTF
    h_unigram = HashingTF(inputCol="filtered_words", outputCol="u_vec", numFeatures=25000)
    h_bigram = HashingTF(inputCol="bigrams", outputCol="b_vec", numFeatures=25000)
    h_trigram = HashingTF(inputCol="trigrams", outputCol="t_vec", numFeatures=25000)
    
    # Combine all feature vectors into a single feature vector
    assembler = VectorAssembler(inputCols=["u_vec", "b_vec", "t_vec"], outputCol="rawFeatures")
    
    # Apply TF-IDF weighting
    idf = IDF(inputCol="rawFeatures", outputCol="features")

    # Pipeline for Naive Bayes (TF features only)
    nb_pipe = Pipeline(stages=[tokenizer, remover, ngram_2, ngram_3, h_unigram, h_bigram, h_trigram, assembler])
    
    # Pipeline for LR and SVM models using TF-IDF features
    tfidf_pipe = Pipeline(stages=[tokenizer, remover, ngram_2, ngram_3, h_unigram, h_bigram, h_trigram, assembler, idf])
    
    return nb_pipe, tfidf_pipe