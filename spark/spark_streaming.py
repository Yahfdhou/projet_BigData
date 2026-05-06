from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, lower, regexp_replace, from_json, coalesce, lit,
    length, size, split, year, month, dayofweek, to_timestamp, udf
)
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, ArrayType
from pyspark.ml import PipelineModel
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, NGram

# ── Initialisation Spark ──────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("AmazonReviewsStreaming") \
    .master("local[*]") \
    .config("spark.driver.memory", "2g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# ── Chargement du modèle ──────────────────────────────────────────────────────
model = PipelineModel.load("/models/best_model")
print("✅ Modèle chargé")

# ── Schéma des messages Kafka ─────────────────────────────────────────────────
schema = StructType([
    StructField("id",         StringType(),  True),
    StructField("product_id", StringType(),  True),
    StructField("user_id",    StringType(),  True),
    StructField("score",      IntegerType(), True),
    StructField("summary",    StringType(),  True),
    StructField("text",       StringType(),  True),
    StructField("time",       StringType(),  True),
    StructField("timestamp",  StringType(),  True),
])

# ── Lecture depuis Kafka ──────────────────────────────────────────────────────
df_raw = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "kafka:29092") \
    .option("subscribe", "amazon-reviews") \
    .option("startingOffsets", "earliest") \
    .load()

df_parsed = df_raw.select(
    from_json(col("value").cast("string"), schema).alias("data")
).select("data.*")

# ── Remplacer les nulls ───────────────────────────────────────────────────────
df_parsed = df_parsed \
    .withColumn("text",    coalesce(col("text"),    lit(""))) \
    .withColumn("summary", coalesce(col("summary"), lit("")))

# ── Nettoyage texte + summary (identique à train_model.py) ───────────────────
def spark_clean(c):
    """Même pipeline de nettoyage que train_model.py."""
    return (
        regexp_replace(
        regexp_replace(
        regexp_replace(
        regexp_replace(
        regexp_replace(
            lower(c),
        r'<[^>]+>',               ' '),
        r'https?://\S+|www\.\S+', ' '),
        r"n\'t", ' not'),
        r"\'re", ' are'),
        r'[^a-z\s]',              ' ')
    )

df_clean = df_parsed \
    .withColumn("clean_text",    coalesce(spark_clean(col("text")),    lit(""))) \
    .withColumn("clean_summary", coalesce(spark_clean(col("summary")), lit("")))

# ── Tokenisation + bigrams + combined columns ───────────────────────────────
STOP_WORDS = StopWordsRemover.loadDefaultStopWords("english")

tokenizer_text = RegexTokenizer(inputCol="clean_text", outputCol="words_text", pattern="\\W")
stopwords_text = StopWordsRemover(inputCol="words_text", outputCol="filtered_text", stopWords=STOP_WORDS)
ngram_text = NGram(n=2, inputCol="filtered_text", outputCol="bigrams_text")

tokenizer_sum = RegexTokenizer(inputCol="clean_summary", outputCol="words_sum", pattern="\\W")
stopwords_sum = StopWordsRemover(inputCol="words_sum", outputCol="filtered_sum", stopWords=STOP_WORDS)
ngram_sum = NGram(n=2, inputCol="filtered_sum", outputCol="bigrams_sum")


@udf(ArrayType(StringType()))
def concat_tokens(left_tokens, right_tokens):
    return list(left_tokens or []) + list(right_tokens or [])


df_clean = tokenizer_text.transform(df_clean)
df_clean = stopwords_text.transform(df_clean)
df_clean = ngram_text.transform(df_clean)
df_clean = tokenizer_sum.transform(df_clean)
df_clean = stopwords_sum.transform(df_clean)
df_clean = ngram_sum.transform(df_clean)
df_clean = df_clean \
    .withColumn("combined_text", concat_tokens(col("filtered_text"), col("bigrams_text"))) \
    .withColumn("combined_sum",  concat_tokens(col("filtered_sum"),  col("bigrams_sum")))

# ── Features numériques (requises par le VectorAssembler du modèle) ───────────
df_clean = df_clean \
    .withColumn("helpfulness_ratio", lit(0.0)) \
    .withColumn("review_time",       to_timestamp(col("time").cast("long"))) \
    .withColumn("year",              year(col("review_time")).cast("double")) \
    .withColumn("month",             month(col("review_time")).cast("double")) \
    .withColumn("dayofweek",         dayofweek(col("review_time")).cast("double")) \
    .withColumn("text_length",       length(col("text")).cast("double")) \
    .withColumn("summary_length",    length(col("summary")).cast("double")) \
    .withColumn("word_count",        size(split(col("text"), " ")).cast("double")) \
    .withColumn("exclamation_count",  (length(col("text")) - length(regexp_replace(col("text"), "!", ""))).cast("double")) \
    .withColumn("question_count",     (length(col("text")) - length(regexp_replace(col("text"), r"\\?", ""))).cast("double")) \
    .withColumn("upper_ratio",        (
        length(regexp_replace(col("text"), "[^A-Z]", "")) / (length(col("text")) + lit(1))
    ).cast("double")) \
    .fillna({
        "year": 0.0, "month": 0.0, "dayofweek": 0.0,
        "text_length": 0.0, "summary_length": 0.0, "word_count": 0.0,
        "exclamation_count": 0.0, "question_count": 0.0, "upper_ratio": 0.0
    })

# ── Prédiction ────────────────────────────────────────────────────────────────
df_predictions = model.transform(df_clean)

# ── Sauvegarde dans MongoDB ───────────────────────────────────────────────────
def save_to_mongo(batch_df, batch_id):
    try:
        batch_df = batch_df.filter(col("text").isNotNull() & (col("text") != ""))
        count = batch_df.count()
        if count == 0:
            return

        from pymongo import MongoClient
        records = batch_df.select(
            "id", "product_id", "user_id", "score",
            "text", "summary", "time", "prediction"
        ).toPandas().to_dict("records")

        client = MongoClient("mongodb://mongodb:27017/")
        db = client["amazon_reviews"]
        db["streaming_predictions"].insert_many(records)
        client.close()
        print(f"✅ Batch {batch_id} : {count} prédictions sauvegardées")
    except Exception as e:
        print(f"❌ Erreur batch {batch_id}: {e}")

# ── Lancement du streaming ────────────────────────────────────────────────────
query = df_predictions.writeStream \
    .foreachBatch(save_to_mongo) \
    .outputMode("append") \
    .trigger(processingTime="10 seconds") \
    .start()

print("🔥 Spark Streaming démarré — en attente de messages Kafka...")
query.awaitTermination()