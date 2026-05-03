import re
import unicodedata
import os
import shutil
import datetime

# ── NLP ──────────────────────────────────────────────────────
# Stopwords intégrés en dur (pas besoin de téléchargement NLTK)
STOP_EN = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
    "she", "her", "hers", "herself", "it", "its", "itself", "they", "them",
    "their", "theirs", "themselves", "what", "which", "who", "whom", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "having", "do", "does", "did", "doing",
    "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "both", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "just",
    "will", "should", "now", "d", "ll", "m", "o", "re", "ve", "y",
    "ain", "ma", "shan", "could", "would", "might", "must", "shall",
    "also", "get", "got", "like", "even", "made", "make", "said", "say",
    "well", "back", "still", "way", "take", "come", "go", "see", "know",
    "look", "think", "want", "use", "find", "give", "tell", "ask", "seem",
    "feel", "try", "leave", "call", "keep", "let", "begin", "show", "hear",
    "play", "run", "move", "live", "believe", "hold", "bring", "happen",
    "write", "provide", "sit", "stand", "lose", "pay", "meet", "include",
    "continue", "set", "learn", "change", "lead", "understand", "watch",
    "follow", "stop", "create", "speak", "read", "spend", "grow", "open",
    "walk", "win", "offer", "remember", "love", "consider", "appear",
    "buy", "wait", "serve", "die", "send", "expect", "build", "stay",
    "fall", "cut", "reach", "kill", "remain", "suggest", "raise", "pass",
    "sell", "require", "report", "decide", "pull", "break", "close", "turn"
}

# Lemmatizer avec fallback si wordnet absent
try:
    from nltk.stem import WordNetLemmatizer
    lemmatizer = WordNetLemmatizer()
    lemmatizer.lemmatize("running", pos="v")  # test rapide
    print("✅ WordNetLemmatizer chargé.")
except Exception:
    class DummyLemmatizer:
        def lemmatize(self, w, pos="n"):
            return w
    lemmatizer = DummyLemmatizer()
    print("⚠️  WordNet absent — lemmatisation désactivée (fallback).")

# ── PySpark ───────────────────────────────────────────────────
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import col, when, udf, coalesce, lit
from pyspark.sql.types import StringType

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    RegexTokenizer, StopWordsRemover,
    HashingTF, IDF, VectorAssembler
)
from pyspark.ml.classification import (
    LogisticRegression, LinearSVC, OneVsRest
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ── MongoDB ───────────────────────────────────────────────────
from pymongo import MongoClient

print("✅ Imports chargés avec succès.")


# ============================================================
# 1. SESSION SPARK
# ============================================================

spark = SparkSession.builder \
    .appName("AmazonReviews_SentimentAnalysis") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .config("spark.executor.memory", "2g") \
    .config("spark.sql.shuffle.partitions", "8") \
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")
print("✅ Spark", spark.version, "démarré.")


# ============================================================
# 2. CHARGEMENT DES DONNÉES
# ============================================================

df = spark.read.csv("/data/Reviews.csv", header=True, inferSchema=True)
df = df.select(
    "Id", "ProductId", "UserId", "Score",
    "Summary", "Text", "Time",
    "HelpfulnessNumerator", "HelpfulnessDenominator"
)
df = df.dropna(subset=["Score", "Text", "Summary"])
df = df.dropDuplicates(["Text"])

print(f"✅ Données chargées : {df.count():,} lignes | {len(df.columns)} colonnes")


# ============================================================
# 3. CRÉATION DU LABEL (négatif / neutre / positif)
# ============================================================

df = df.withColumn("label",
    when(col("Score") < 3,   0.0)
    .when(col("Score") == 3, 1.0)
    .otherwise(2.0)
)

print("Distribution des classes :")
df.groupBy("label").count().orderBy("label").show()


# ============================================================
# 4. NETTOYAGE TEXTE  (UDF Python → Spark)
# ============================================================

# Mots de négation à CONSERVER
NEGATION_WORDS = {
    'not', 'no', 'never', 'neither', 'nor', 'none',
    "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent",
    "cant", "cannot", "couldnt", "wont", "wouldnt", "shouldnt",
    "havent", "hasnt", "hadnt", "mustnt", "mightn", "neednt",
    'ain', 'aren', 'couldn', 'didn', 'doesn', 'hadn', 'hasn',
    'haven', 'isn', 'mightn', 'mustn', 'needn', 'shan', 'shouldn',
    'wasn', 'weren', 'won', 'wouldn'
}

CUSTOM_STOPWORDS = STOP_EN - NEGATION_WORDS


def expand_contractions(text: str) -> str:
    contractions = {
        r"can\'t":     "cannot",    r"won\'t":    "will not",
        r"don\'t":     "do not",    r"doesn\'t":  "does not",
        r"didn\'t":    "did not",   r"isn\'t":    "is not",
        r"aren\'t":    "are not",   r"wasn\'t":   "was not",
        r"weren\'t":   "were not",  r"couldn\'t": "could not",
        r"shouldn\'t": "should not",r"wouldn\'t": "would not",
        r"haven\'t":   "have not",  r"hasn\'t":   "has not",
        r"hadn\'t":    "had not",   r"mustn\'t":  "must not",
        r"mightn\'t":  "might not", r"needn\'t":  "need not",
        r"\'re": " are", r"\'s": " is",  r"\'d": " would",
        r"\'ll": " will",r"\'ve": " have",r"\'m": " am",
        r"\'t":  " not",
    }
    for pat, rep in sorted(contractions.items(), key=lambda x: len(x[0]), reverse=True):
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return text


def handle_negation(text: str) -> str:
    tokens = text.split()
    result, i = [], 0
    neg_set = {'not', 'no', 'never', 'cannot', 'none'}
    while i < len(tokens):
        if tokens[i] in neg_set and i + 1 < len(tokens):
            result.append(f"{tokens[i]}_{tokens[i+1]}")
            i += 2
        else:
            result.append(tokens[i])
            i += 1
    return ' '.join(result)


def clean_text_full(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""

    text = unicodedata.normalize('NFC', text)

    text = re.sub(
        r'[\u0022\u0027\u0060\u00AB\u00BB'
        r'\u2018\u2019\u201A\u201B\u201C\u201D\u201E\u201F\u2039\u203A]',
        '', text
    )

    text = expand_contractions(text)

    emoji_pat = re.compile(
        '['
        u'\U0001F600-\U0001F64F'
        u'\U0001F300-\U0001F5FF'
        u'\U0001F680-\U0001F6FF'
        u'\U0001F700-\U0001F77F'
        u'\U0001F780-\U0001F7FF'
        u'\U0001F800-\U0001F8FF'
        u'\U0001F900-\U0001F9FF'
        u'\U0001FA00-\U0001FA6F'
        u'\U0001FA70-\U0001FAFF'
        u'\U00002702-\U000027B0'
        u'\U000024C2-\U0001F251'
        ']+', flags=re.UNICODE
    )
    text = emoji_pat.sub(' ', text)
    text = text.encode('ascii', errors='ignore').decode('ascii')

    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)

    tokens = text.split()
    tokens = [
        lemmatizer.lemmatize(w, pos='v') if hasattr(lemmatizer, '__class__') and lemmatizer.__class__.__name__ != 'DummyLemmatizer'
        else lemmatizer.lemmatize(w)
        for w in tokens
        if w not in CUSTOM_STOPWORDS and len(w) > 1
    ]

    text = handle_negation(' '.join(tokens))
    return re.sub(r'\s+', ' ', text).strip()


clean_text_udf = udf(clean_text_full, StringType())

df = df.withColumn("clean_text",    clean_text_udf(col("Text")))
df = df.withColumn("clean_summary", clean_text_udf(col("Summary")))
df = df.filter(col("clean_text") != "")

print(f"✅ Nettoyage terminé. Lignes après nettoyage : {df.count():,}")


# ============================================================
# 5. FEATURES NUMÉRIQUES
# ============================================================

df = df.withColumn("helpfulness_ratio",
    when(col("HelpfulnessDenominator") > 0,
         col("HelpfulnessNumerator") / col("HelpfulnessDenominator"))
    .otherwise(0.0)
)

df = df.withColumn("review_time", col("Time").cast("timestamp"))
df = df.withColumn("year",        F.year("review_time"))
df = df.withColumn("month",       F.month("review_time"))
df = df.withColumn("dayofweek",   F.dayofweek("review_time"))
df = df.withColumn("text_length",    F.length(col("Text")))
df = df.withColumn("summary_length", F.length(col("Summary")))
df = df.withColumn("word_count",     F.size(F.split(col("Text"), " ")))

df = df.fillna({
    "helpfulness_ratio": 0.0,
    "year":              0,
    "month":             0,
    "dayofweek":         0,
    "text_length":       0,
    "summary_length":    0,
    "word_count":        0,
})

for c in ["year", "month", "dayofweek", "text_length", "summary_length", "word_count"]:
    df = df.withColumn(c, col(c).cast("double"))

print("✅ Features numériques créées.")


# ============================================================
# 6. SPLIT TRAIN / VAL / TEST
# ============================================================

train_df, temp_df = df.randomSplit([0.80, 0.20], seed=42)
val_df,   test_df = temp_df.randomSplit([0.50, 0.50], seed=42)

train_df.cache()
val_df.cache()
test_df.cache()

print(f"Train : {train_df.count():,} | Val : {val_df.count():,} | Test : {test_df.count():,}")


# ============================================================
# 7. PIPELINE TF-IDF
# ============================================================

tok_text = RegexTokenizer(inputCol="clean_text",    outputCol="words_text",    pattern="\\W")
sw_text  = StopWordsRemover(inputCol="words_text",  outputCol="filtered_text",
                             stopWords=list(CUSTOM_STOPWORDS))
htf_text = HashingTF(inputCol="filtered_text",      outputCol="raw_text",      numFeatures=8000)
idf_text = IDF(inputCol="raw_text",                 outputCol="feat_text",     minDocFreq=5)

tok_sum  = RegexTokenizer(inputCol="clean_summary", outputCol="words_sum",     pattern="\\W")
sw_sum   = StopWordsRemover(inputCol="words_sum",   outputCol="filtered_sum",
                             stopWords=list(CUSTOM_STOPWORDS))
htf_sum  = HashingTF(inputCol="filtered_sum",       outputCol="raw_sum",       numFeatures=3000)
idf_sum  = IDF(inputCol="raw_sum",                  outputCol="feat_sum",      minDocFreq=3)

assembler = VectorAssembler(
    inputCols=[
        "feat_text", "feat_sum",
        "helpfulness_ratio", "year", "month", "dayofweek",
        "text_length", "summary_length", "word_count"
    ],
    outputCol="features",
    handleInvalid="keep"
)

feat_pipeline = Pipeline(stages=[
    tok_text, sw_text, htf_text, idf_text,
    tok_sum,  sw_sum,  htf_sum,  idf_sum,
    assembler
])

print("⏳ Ajustement du pipeline de features...")
feat_model = feat_pipeline.fit(train_df)
train_feat = feat_model.transform(train_df)
val_feat   = feat_model.transform(val_df)
test_feat  = feat_model.transform(test_df)
print("✅ Pipeline TF-IDF terminé.")


# ============================================================
# 8. ENTRAÎNEMENT DES MODÈLES
# ============================================================

lr = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    maxIter=1000,
    regParam=0.01,
    elasticNetParam=0.0,
    family="multinomial"
)

svc_base = LinearSVC(
    featuresCol="features",
    labelCol="label",
    maxIter=3000,
    regParam=1.0,
    tol=1e-4
)
svc = OneVsRest(
    classifier=svc_base,
    labelCol="label",
    featuresCol="features"
)

classifiers = {
    "LogisticRegression": lr,
    "LinearSVC_OvR":      svc
}

evaluator_acc = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="accuracy"
)
evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction", metricName="f1"
)

best_model    = None
best_accuracy = 0.0
best_f1       = 0.0
best_name     = ""
results       = {}

for name, clf in classifiers.items():
    print(f"⏳ Entraînement : {name}")
    trained = clf.fit(train_feat)

    val_preds  = trained.transform(val_feat)
    test_preds = trained.transform(test_feat)

    val_acc  = evaluator_acc.evaluate(val_preds)
    test_acc = evaluator_acc.evaluate(test_preds)
    test_f1  = evaluator_f1.evaluate(test_preds)

    results[name] = {
        "val_accuracy":  round(val_acc,  4),
        "test_accuracy": round(test_acc, 4),
        "test_f1":       round(test_f1,  4)
    }

    print(f"📊  {name}")
    print(f"    Val  Accuracy : {val_acc:.4f}")
    print(f"    Test Accuracy : {test_acc:.4f}  |  F1 : {test_f1:.4f}\n")

    if test_acc > best_accuracy:
        best_accuracy = test_acc
        best_f1       = test_f1
        best_model    = trained
        best_name     = name

print(f"\n🏆 Meilleur modèle : {best_name}")
print(f"   Accuracy : {best_accuracy:.4f}  |  F1 : {best_f1:.4f}")


# ============================================================
# 9. RAPPORT DE CLASSIFICATION DÉTAILLÉ
# ============================================================

from sklearn.metrics import classification_report

pdf_preds = best_model.transform(test_feat).select("label", "prediction").toPandas()

print(f"\n{'='*55}")
print(f"📊  {best_name}  |  Accuracy: {best_accuracy:.4f}  |  F1: {best_f1:.4f}")
print(classification_report(
    pdf_preds["label"],
    pdf_preds["prediction"],
    target_names=['négatif', 'neutre', 'positif']
))


# ============================================================
# 10. SAUVEGARDE DU MEILLEUR MODÈLE
# ============================================================

MODELS_ROOT_PATH = "/models/trained_pipelines"
BEST_MODEL_PATH = "/models/best_model"

for path in [MODELS_ROOT_PATH, BEST_MODEL_PATH]:
    if os.path.exists(path):
        shutil.rmtree(path)
        print(f"🗑️  Ancien modèle supprimé : {path}")

os.makedirs(MODELS_ROOT_PATH, exist_ok=True)

trained_full_pipelines = {}
for model_name, clf in classifiers.items():
    print(f"⏳ Réentraînement du pipeline complet ({model_name}) pour sauvegarde...")
    full_pipeline = Pipeline(stages=[
        tok_text, sw_text, htf_text, idf_text,
        tok_sum,  sw_sum,  htf_sum,  idf_sum,
        assembler,
        clf
    ])
    full_pipeline_model = full_pipeline.fit(train_df)
    model_save_path = f"{MODELS_ROOT_PATH}/{model_name}"
    full_pipeline_model.write().overwrite().save(model_save_path)
    trained_full_pipelines[model_name] = {
        "path": model_save_path,
        "pipeline": full_pipeline_model
    }
    print(f"✅ Pipeline complet sauvegardé : {model_save_path}")

# Keep backward-compatible best model path for existing services.
best_full_pipeline_model = trained_full_pipelines[best_name]["pipeline"]
best_full_pipeline_model.write().overwrite().save(BEST_MODEL_PATH)
print(f"✅ Meilleur modèle sauvegardé : {BEST_MODEL_PATH}")


# ============================================================
# 11. SAUVEGARDE DANS MONGODB
# ============================================================

client = MongoClient("mongodb://mongodb:27017/")
db     = client["amazon_reviews"]

db["model_metrics"].drop()
metrics_docs = []
for name, res in results.items():
    metrics_docs.append({
        "model_name":    name,
        "val_accuracy":  res["val_accuracy"],
        "test_accuracy": res["test_accuracy"],
        "test_f1":       res["test_f1"],
        "is_best":       name == best_name,
        "trained_at":    datetime.datetime.utcnow().isoformat()
    })
db["model_metrics"].insert_many(metrics_docs)
print("✅ Métriques sauvegardées dans MongoDB (model_metrics)")

final_preds_full = best_full_pipeline_model.transform(test_df)

test_sample = final_preds_full.select(
    "Id", "ProductId", "UserId", "Score",
    "Text", "Summary", "Time", "label", "prediction"
).limit(10000)

test_pandas = test_sample.toPandas()
test_pandas["label"]      = test_pandas["label"].astype(int)
test_pandas["prediction"] = test_pandas["prediction"].astype(int)
label_map = {0: "négatif", 1: "neutre", 2: "positif"}
test_pandas["label_str"]      = test_pandas["label"].map(label_map)
test_pandas["prediction_str"] = test_pandas["prediction"].map(label_map)

db["test_predictions"].drop()
db["test_predictions"].insert_many(test_pandas.to_dict("records"))
print(f"✅ {len(test_pandas):,} prédictions sauvegardées dans MongoDB (test_predictions)")

db["best_model_info"].drop()
db["best_model_info"].insert_one({
    "model_name":    best_name,
    "test_accuracy": best_accuracy,
    "test_f1":       best_f1,
    "model_path":    BEST_MODEL_PATH,
    "available_models": {
        name: info["path"] for name, info in trained_full_pipelines.items()
    },
    "saved_at":      datetime.datetime.utcnow().isoformat(),
    "spark_version": spark.version
})
print("✅ Metadata du meilleur modèle sauvegardée (best_model_info)")

client.close()


# ============================================================
# 12. FIN
# ============================================================

train_df.unpersist()
val_df.unpersist()
test_df.unpersist()

spark.stop()
print("\n✅ Pipeline complet terminé avec succès.")
print(f"🏆 Meilleur modèle : {best_name}  |  Accuracy : {best_accuracy:.4f}  |  F1 : {best_f1:.4f}")
