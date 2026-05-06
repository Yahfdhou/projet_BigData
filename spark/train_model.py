"""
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

BALANCING_STRATEGY = "undersample"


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
htf_text = HashingTF(inputCol="filtered_text",      outputCol="raw_text",      numFeatures=3000)
idf_text = IDF(inputCol="raw_text",                 outputCol="feat_text",     minDocFreq=5)

tok_sum  = RegexTokenizer(inputCol="clean_summary", outputCol="words_sum",     pattern="\\W")
sw_sum   = StopWordsRemover(inputCol="words_sum",   outputCol="filtered_sum",
                             stopWords=list(CUSTOM_STOPWORDS))
htf_sum  = HashingTF(inputCol="filtered_sum",       outputCol="raw_sum",       numFeatures=1000)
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

"""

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
from pyspark.sql.types import StringType, DoubleType

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import (
    RegexTokenizer, StopWordsRemover,
    HashingTF, IDF, VectorAssembler, PCA, StandardScaler
)
from pyspark.ml.classification import (
    LogisticRegression, NaiveBayes, DecisionTreeClassifier
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# ── MongoDB ───────────────────────────────────────────────────
from pymongo import MongoClient
import numpy as np

print("✅ Imports chargés avec succès.")

BALANCING_STRATEGY = os.getenv("BALANCING_STRATEGY", "undersample").strip().lower()


# ============================================================
# FONCTIONS AVANCEES POUR DESEQUILIBRE SEVERE
# ============================================================

def build_under_sampled_train_df(train_df, label_col="label", seed=42):
    """
    Sous-echantillonne la classe majoritaire pour equilibrer l'entraînement.

    On conserve toutes les classes minoritaires et on reduit chaque classe
    majoritaire a la taille de la plus petite classe presente.
    """
    class_counts = {
        float(row[label_col]): int(row["count"])
        for row in train_df.groupBy(label_col).count().collect()
    }

    if not class_counts:
        return train_df

    target_count = min(class_counts.values())
    fractions = {
        label: min(1.0, target_count / count) if count > 0 else 0.0
        for label, count in class_counts.items()
    }

    print("\n📉 SOUS-ECHANTILLONNAGE PAR CLASSE (train):")
    for label in sorted(class_counts):
        count = class_counts[label]
        fraction = fractions[label]
        print(f"   label={int(label)} | count={count:,} | fraction={fraction:.4f}")

    sampled_df = train_df.sampleBy(label_col, fractions=fractions, seed=seed)
    sampled_df.cache()

    sampled_counts = sampled_df.groupBy(label_col).count().orderBy(label_col).collect()
    print("✅ Répartition après sous-échantillonnage :")
    for row in sampled_counts:
        print(f"   label={int(float(row[label_col]))} | count={int(row['count']):,}")

    return sampled_df


def build_over_sampled_train_df(train_df, label_col="label", seed=42):
    """
    Sur-echantillonne les classes minoritaires jusqu'a la taille de la classe majoritaire.
    """
    class_counts = {
        float(row[label_col]): int(row["count"])
        for row in train_df.groupBy(label_col).count().collect()
    }

    if not class_counts:
        return train_df

    target_count = max(class_counts.values())
    print("\n📈 SUR-ECHANTILLONNAGE PAR CLASSE (train):")

    sampled_parts = []
    for label in sorted(class_counts):
        count = class_counts[label]
        if count <= 0:
            continue

        cls_df = train_df.filter(col(label_col) == float(label))
        if count < target_count:
            ratio = target_count / count
            sampled = cls_df.sample(withReplacement=True, fraction=ratio, seed=seed).limit(target_count)
            print(f"   label={int(label)} | count={count:,} | ratio={ratio:.4f} (withReplacement)")
        else:
            sampled = cls_df
            print(f"   label={int(label)} | count={count:,} | ratio=1.0000")

        sampled_parts.append(sampled)

    balanced_df = sampled_parts[0]
    for part in sampled_parts[1:]:
        balanced_df = balanced_df.unionByName(part)

    balanced_df.cache()
    balanced_counts = balanced_df.groupBy(label_col).count().orderBy(label_col).collect()
    print("✅ Répartition après sur-échantillonnage :")
    for row in balanced_counts:
        print(f"   label={int(float(row[label_col]))} | count={int(row['count']):,}")

    return balanced_df


def clean_numeric_columns(df):
    """
    Nettoie les colonnes numeriques de helpfulness et borne le ratio entre 0 et 1.
    """
    return (
        df.withColumn(
            "HelpfulnessNumerator",
            when(col("HelpfulnessNumerator").isNull(), 0)
            .when(col("HelpfulnessNumerator") < 0, 0)
            .otherwise(col("HelpfulnessNumerator"))
            .cast("double")
        )
        .withColumn(
            "HelpfulnessDenominator",
            when(col("HelpfulnessDenominator").isNull(), 0)
            .when(col("HelpfulnessDenominator") < 0, 0)
            .otherwise(col("HelpfulnessDenominator"))
            .cast("double")
        )
        .withColumn(
            "helpfulness_ratio",
            when(col("HelpfulnessDenominator") == 0, 0.0)
            .otherwise(col("HelpfulnessNumerator") / col("HelpfulnessDenominator"))
        )
        .withColumn(
            "helpfulness_ratio",
            when(col("helpfulness_ratio") > 1.0, 1.0)
            .when(col("helpfulness_ratio") < 0.0, 0.0)
            .otherwise(col("helpfulness_ratio"))
            .cast("double")
        )
    )


def optimize_decision_thresholds(val_preds_df):
    """
    Optimise automatiquement les thresholds par classe sur la validation
    pour maximiser le Macro-F1.
    """
    print("\n🎯 OPTIMISATION DES DECISION THRESHOLDS (validation):")

    rows = val_preds_df.select("label", "probability").collect()
    if not rows:
        fallback = {0: 1.0, 1: 1.0, 2: 1.0}
        print("   ⚠️ Validation vide, thresholds par défaut utilisés.")
        return fallback

    y_true = np.array([int(float(r["label"])) for r in rows], dtype=np.int32)
    probs = np.array([list(r["probability"]) for r in rows], dtype=np.float64)

    # Grille compacte pour limiter le cout tout en couvrant des cas utiles.
    search_grid = [0.30, 0.50, 0.70, 0.90, 1.10]
    eps = 1e-9

    best_thresholds = {0: 1.0, 1: 1.0, 2: 1.0}
    best_macro_f1 = -1.0

    def _macro_f1_numpy(y, yhat):
        f1_vals = []
        for c in (0, 1, 2):
            tp = np.sum((y == c) & (yhat == c))
            fp = np.sum((y != c) & (yhat == c))
            fn = np.sum((y == c) & (yhat != c))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            f1_vals.append(f1)
        return float(sum(f1_vals) / len(f1_vals))

    for t0 in search_grid:
        for t1 in search_grid:
            for t2 in search_grid:
                scaled = probs / np.array([max(t0, eps), max(t1, eps), max(t2, eps)], dtype=np.float64)
                y_pred = np.argmax(scaled, axis=1)
                macro_f1 = _macro_f1_numpy(y_true, y_pred)
                if macro_f1 > best_macro_f1:
                    best_macro_f1 = macro_f1
                    best_thresholds = {0: float(t0), 1: float(t1), 2: float(t2)}

    print(
        f"   Best thresholds => class0={best_thresholds[0]:.2f}, "
        f"class1={best_thresholds[1]:.2f}, class2={best_thresholds[2]:.2f}"
    )
    print(f"   Best validation macro-F1 (grid): {best_macro_f1:.4f}")
    return best_thresholds


def apply_thresholds_to_predictions(pred_df, thresholds, output_col="prediction_adj"):
    """
    Applique un ajustement de decision base sur les probabilites:
    score_i = proba_i / threshold_i puis argmax(score_i)
    """
    safe_thresholds = {int(k): float(v) for k, v in thresholds.items()}

    def _predict_with_thresholds(probability):
        if probability is None:
            return None
        probs = list(probability)
        if len(probs) == 0:
            return None

        best_idx = 0
        best_score = -1.0
        for i, p in enumerate(probs):
            t = safe_thresholds.get(i, 1.0)
            score = float(p) / max(float(t), 1e-9)
            if score > best_score:
                best_score = score
                best_idx = i
        return float(best_idx)

    threshold_udf = udf(_predict_with_thresholds, DoubleType())
    out_df = pred_df.withColumn(output_col, threshold_udf(col("probability")))
    # Fallback defensif si probability indisponible.
    return out_df.withColumn(output_col, coalesce(col(output_col), col("prediction").cast("double")))


# ============================================================
# 1. SESSION SPARK
# ============================================================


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

df = clean_numeric_columns(df)
print("✅ Colonnes numériques nettoyées (Helpfulness + ratio borné).")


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

# Distribution originale du train (avant reequilibrage) pour class weights robustes.
raw_train_class_counts = {
    float(row["label"]): int(row["count"])
    for row in train_df.groupBy("label").count().collect()
}


# ============================================================
# 7. PIPELINE TF-IDF
# ============================================================

tok_text = RegexTokenizer(inputCol="clean_text",    outputCol="words_text",    pattern="\\W")
sw_text  = StopWordsRemover(inputCol="words_text",  outputCol="filtered_text",
                             stopWords=list(CUSTOM_STOPWORDS))
htf_text = HashingTF(inputCol="filtered_text",      outputCol="raw_text",      numFeatures=800)
idf_text = IDF(inputCol="raw_text",                 outputCol="feat_text",     minDocFreq=5)

tok_sum  = RegexTokenizer(inputCol="clean_summary", outputCol="words_sum",     pattern="\\W")
sw_sum   = StopWordsRemover(inputCol="words_sum",   outputCol="filtered_sum",
                             stopWords=list(CUSTOM_STOPWORDS))
htf_sum  = HashingTF(inputCol="filtered_sum",       outputCol="raw_sum",       numFeatures=300)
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
# 7.0. REEQUILIBRAGE DU TRAIN SET (configurable)
# ============================================================

if BALANCING_STRATEGY == "undersample":
    train_feat = build_under_sampled_train_df(train_feat)
    print("✅ Sous-échantillonnage appliqué au train set.")
elif BALANCING_STRATEGY == "oversample":
    train_feat = build_over_sampled_train_df(train_feat)
    print("✅ Sur-échantillonnage appliqué au train set.")
elif BALANCING_STRATEGY == "none":
    print("ℹ️  Aucun rééquilibrage appliqué au train set (BALANCING_STRATEGY=none).")
else:
    print(f"⚠️  BALANCING_STRATEGY inconnu: {BALANCING_STRATEGY}. Fallback -> undersample")
    train_feat = build_under_sampled_train_df(train_feat)
    BALANCING_STRATEGY = "undersample"
    print("✅ Sous-échantillonnage appliqué au train set.")


# ============================================================
# 7.1. STANDARDISATION (Normalisation des features)
# ============================================================

scaler = StandardScaler(
    inputCol="features",
    outputCol="features_scaled",
    withMean=False,
    withStd=True
)

print("⏳ Standardisation des features...")
scaler_model = scaler.fit(train_feat)
train_feat = scaler_model.transform(train_feat)
val_feat   = scaler_model.transform(val_feat)
test_feat  = scaler_model.transform(test_feat)

# Renommer la colonne scaled en "features" pour PCA
train_feat = train_feat.drop("features").withColumnRenamed("features_scaled", "features")
val_feat   = val_feat.drop("features").withColumnRenamed("features_scaled", "features")
test_feat  = test_feat.drop("features").withColumnRenamed("features_scaled", "features")

print("✅ Features standardisees.")

# NOTE: PCA centering causes negative values incompatible with NaiveBayes.
# We use 1100+ features directly which is still reasonable after HashingTF reduction.
# This allows both LogisticRegression and NaiveBayes to work properly.


# ============================================================
# 7.2. FONCTION DE METRIQUES ROBUSTES
# ============================================================

def compute_multiclass_metrics_from_confusion(pred_df, labels=(0.0, 1.0, 2.0)):
    """
    Calcule des metriques robustes a partir de la matrice de confusion:
    - macro_f1: moyenne des F1 par classe (equitable pour classes desequilibrees)
    - balanced_accuracy: moyenne des recalls par classe
    - per_class: detail precision/recall/F1/support par classe
    """
    cm_rows = pred_df.groupBy("label", "prediction_adj").count().collect()
    cm = {(float(r["label"]), float(r["prediction_adj"])): int(r["count"]) for r in cm_rows}

    per_class = {}
    f1_values = []
    recalls = []

    for c in labels:
        tp = cm.get((c, c), 0)
        fp = sum(cm.get((other, c), 0) for other in labels if other != c)
        fn = sum(cm.get((c, other), 0) for other in labels if other != c)
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[c] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support
        }
        f1_values.append(f1)
        recalls.append(recall)

    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    balanced_accuracy = sum(recalls) / len(recalls) if recalls else 0.0

    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "per_class": per_class
    }

print("✅ Fonction de metriques robustes chargee.")


# ============================================================
# 8. CALCUL DES POIDS DE CLASSES (Class Weights)
# ============================================================

# Calculer les poids inversement proportionnels à la fréquence des classes
# en utilisant le train original (avant undersampling/oversampling).
class_counts_dict = raw_train_class_counts
total_samples = sum(class_counts_dict.values())
num_classes = len(class_counts_dict)

class_weights = {}
for label, count in sorted(class_counts_dict.items()):
    weight = total_samples / (num_classes * count)
    class_weights[label] = weight
    print(f"   Classe {int(label)}: count={count:,} → weight={weight:.4f}")

print(f"\n📊 Poids des classes (total={total_samples:,}, classes={num_classes}):")
for label in sorted(class_weights.keys()):
    print(f"   label={int(label)}: {class_weights[label]:.4f}")


# ============================================================
# 8. ENTRAÎNEMENT DES MODELES AVANCES
# ============================================================

# MODELE 1: LOGISTIC REGRESSION AMELIOREE AVEC CLASS WEIGHTS
# Parametres tuned apres experimentation pour classes desequilibrees:
# - regParam petit: permet au poids de dominer
# - maxIter haut: convergence complete
# - elasticNetParam=0: L2 regularization (plus stable que L1 pour multiclass)
# - weightCol: applique les poids par instance
from pyspark.sql.functions import col, when

# Ajouter la colonne de poids au dataframe
train_feat_weighted = train_feat.withColumn(
    "weight",
    when(col("label") == 0.0, class_weights[0.0])
    .when(col("label") == 1.0, class_weights[1.0])
    .otherwise(class_weights[2.0])
)
val_feat_weighted = val_feat.withColumn(
    "weight",
    when(col("label") == 0.0, class_weights[0.0])
    .when(col("label") == 1.0, class_weights[1.0])
    .otherwise(class_weights[2.0])
)
test_feat_weighted = test_feat.withColumn(
    "weight",
    when(col("label") == 0.0, class_weights[0.0])
    .when(col("label") == 1.0, class_weights[1.0])
    .otherwise(class_weights[2.0])
)

lr_advanced = LogisticRegression(
    featuresCol="features",
    labelCol="label",
    weightCol="weight",           # ✅ Appliquer les poids de classes
    maxIter=2000,                 # Augmente pour convergence
    regParam=0.001,               # Tres petit (laisse les features dominer)
    elasticNetParam=0.0,          # L2 regularization
    family="multinomial",
    standardization=True          # Normalise les features
)

# MODELE 2: NAIVE BAYES CLASSIFIER
# Works well with non-negative features from TF-IDF (no PCA which would introduce negative values)
nb = NaiveBayes(
    featuresCol="features",
    labelCol="label",
    modelType="multinomial",
    smoothing=1.0
)

classifiers = {
    "LogisticRegression_Weighted": lr_advanced,
    "NaiveBayes": nb
}

model_thresholds = {}

evaluator_acc = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction_adj", metricName="accuracy"
)
evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="label", predictionCol="prediction_adj", metricName="f1"
)

best_model    = None
best_accuracy = 0.0
best_f1       = 0.0
best_macro_f1 = -1.0
best_bal_acc  = 0.0
best_name     = ""
results       = {}
trained_models = {}

print("\n" + "="*70)
print(f"PHASE D ENTRAINEMENT: MODELES AVANCES AVEC {BALANCING_STRATEGY.upper()}")
print("="*70)

for name, clf in classifiers.items():
    print(f"\n⏳ Entrainement : {name}")
    
    # Utiliser les données pondérées pour LogisticRegression
    if name == "LogisticRegression_Weighted":
        trained = clf.fit(train_feat_weighted)
        train_data = train_feat_weighted
        val_data = val_feat_weighted
        test_data = test_feat_weighted
    else:
        trained = clf.fit(train_feat)
        train_data = train_feat
        val_data = val_feat
        test_data = test_feat
    
    trained_models[name] = trained

    val_preds_raw  = trained.transform(val_data)
    test_preds_raw = trained.transform(test_data)

    # Optimiser les thresholds pour chaque modele a partir de la validation.
    optimal_thresholds = optimize_decision_thresholds(val_preds_raw)
    model_thresholds[name] = optimal_thresholds

    val_preds  = apply_thresholds_to_predictions(val_preds_raw, optimal_thresholds)
    test_preds = apply_thresholds_to_predictions(test_preds_raw, optimal_thresholds)

    val_acc  = evaluator_acc.evaluate(val_preds)
    test_acc = evaluator_acc.evaluate(test_preds)
    test_f1  = evaluator_f1.evaluate(test_preds)

    # Metriques robustes au desequilibre
    val_extra = compute_multiclass_metrics_from_confusion(val_preds)
    test_extra = compute_multiclass_metrics_from_confusion(test_preds)

    results[name] = {
        "val_accuracy":  round(val_acc,  4),
        "val_macro_f1":  round(val_extra["macro_f1"], 4),
        "val_bal_acc":   round(val_extra["balanced_accuracy"], 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1":       round(test_f1,  4),
        "test_macro_f1": round(test_extra["macro_f1"], 4),
        "test_bal_acc":  round(test_extra["balanced_accuracy"], 4)
    }

    print(f"📊 {name}")
    print(f"    Val  Accuracy : {val_acc:.4f}  |  Macro-F1 : {val_extra['macro_f1']:.4f}  |  Balanced-Acc : {val_extra['balanced_accuracy']:.4f}")
    print(f"    Test Accuracy : {test_acc:.4f}  |  Macro-F1 : {test_extra['macro_f1']:.4f}  |  Balanced-Acc : {test_extra['balanced_accuracy']:.4f}")
    
    # CRITERE DE SELECTION ROBUSTE:
    # 1) Meilleur Val Macro-F1 (equitable pour minorites)
    # 2) Tie-break: meilleur Val Balanced-Acc
    if (val_extra["macro_f1"] > best_macro_f1) or (
        abs(val_extra["macro_f1"] - best_macro_f1) < 1e-12 and val_extra["balanced_accuracy"] > best_bal_acc
    ):
        best_accuracy = test_acc
        best_f1       = test_f1
        best_macro_f1 = val_extra["macro_f1"]
        best_bal_acc  = val_extra["balanced_accuracy"]
        best_model    = trained
        best_name     = name

print(f"\n{'='*70}")
print(f"🏆 MEILLEUR MODELE : {best_name}")
print(f"   Selection (Val Macro-F1) : {best_macro_f1:.4f}  |  Balanced-Acc : {best_bal_acc:.4f}")
print(f"   Performance (Test)       : Accuracy={best_accuracy:.4f}  |  Macro-F1={results[best_name]['test_macro_f1']:.4f}")
print("="*70)


# ============================================================
# 8.1. OPTIMISATION DES DECISION THRESHOLDS
# ============================================================

best_thresholds = model_thresholds.get(best_name, {0: 1.0, 1: 1.0, 2: 1.0})
best_test_preds = apply_thresholds_to_predictions(best_model.transform(test_feat), best_thresholds)
best_test_extra = compute_multiclass_metrics_from_confusion(best_test_preds.select("label", "prediction_adj"))



# ============================================================
# 9. RAPPORT DE CLASSIFICATION DETAILLE
# ============================================================

from sklearn.metrics import classification_report

pdf_preds = best_test_preds.select("label", col("prediction_adj").alias("prediction")).toPandas()

print(f"\n{'='*70}")
print(f"📊 RAPPORT FINAL - {best_name}")
print(f"   Accuracy    : {best_accuracy:.4f}")
print(f"   Macro-F1    : {best_test_extra['macro_f1']:.4f}")
print(f"   Balanced-Acc: {best_test_extra['balanced_accuracy']:.4f}")
print(f"{'='*70}")

print("\n📋 METRIQUES PAR CLASSE (Test Set):")
for cls, metrics in best_test_extra["per_class"].items():
    label_name = ["NEGATIVE", "NEUTRAL", "POSITIVE"][int(cls)]
    print(
        f"   [{label_name:8}] Precision={metrics['precision']:.4f} | Recall={metrics['recall']:.4f} | "
        f"F1={metrics['f1']:.4f} | Support={metrics['support']}"
    )

print("\n" + "="*70)
print("CLASSIFICATION REPORT (sklearn):")
print("="*70)
print(classification_report(
    pdf_preds["label"],
    pdf_preds["prediction"],
    target_names=['NEGATIVE', 'NEUTRAL', 'POSITIVE']
))


# ============================================================
# 10. RESUME COMPARATIF TOUS LES MODELES
# ============================================================

print("\n" + "="*70)
print("RESUME COMPARATIF - TOUS LES MODELES")
print("="*70)
print(f"{'Modele':<30} {'Val Macro-F1':>15} {'Val Bal-Acc':>15} {'Test Macro-F1':>15}")
print("-"*70)
for model_name, res in results.items():
    marker = " ✅ BEST" if model_name == best_name else ""
    print(f"{model_name:<30} {res['val_macro_f1']:>15.4f} {res['val_bal_acc']:>15.4f} {res['test_macro_f1']:>15.4f}{marker}")
print("="*70)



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
    print(f"⏳ Construction du pipeline complet sauvegardé ({model_name})...")
    full_pipeline_model = PipelineModel(stages=feat_model.stages + [trained_models[model_name]])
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
        "val_macro_f1":  res["val_macro_f1"],
        "val_bal_acc":   res["val_bal_acc"],
        "test_accuracy": res["test_accuracy"],
        "test_f1":       res["test_f1"],
        "test_macro_f1": res["test_macro_f1"],
        "test_bal_acc":  res["test_bal_acc"],
        "is_best":       name == best_name,
        "balancing_strategy": BALANCING_STRATEGY,
        "trained_at":    datetime.datetime.utcnow().isoformat()
    })
db["model_metrics"].insert_many(metrics_docs)
print("✅ Métriques sauvegardées dans MongoDB (model_metrics)")

final_preds_full_raw = best_full_pipeline_model.transform(test_df)
final_preds_full = apply_thresholds_to_predictions(final_preds_full_raw, best_thresholds)

test_sample = final_preds_full.select(
    "Id", "ProductId", "UserId", "Score",
    "Text", "Summary", "Time", "label",
    col("prediction").alias("prediction_raw"),
    col("prediction_adj").alias("prediction")
).limit(10000)

test_pandas = test_sample.toPandas()
test_pandas["label"]      = test_pandas["label"].astype(int)
test_pandas["prediction"] = test_pandas["prediction"].astype(int)
label_map = {0: "NEGATIVE", 1: "NEUTRAL", 2: "POSITIVE"}
test_pandas["label_str"]      = test_pandas["label"].map(label_map)
test_pandas["prediction_str"] = test_pandas["prediction"].map(label_map)

db["test_predictions"].drop()
db["test_predictions"].insert_many(test_pandas.to_dict("records"))
print(f"✅ {len(test_pandas):,} prédictions sauvegardées dans MongoDB (test_predictions)")

db["best_model_info"].drop()

def stringify_keys(obj):
    """Recursively convert dictionary keys to strings for MongoDB compatibility."""
    if isinstance(obj, dict):
        return {str(k): stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [stringify_keys(x) for x in obj]
    return obj

best_model_doc = {
    "model_name":    best_name,
    "test_accuracy": best_accuracy,
    "test_f1":       best_f1,
    "test_macro_f1": round(best_test_extra["macro_f1"], 4),
    "test_bal_acc":  round(best_test_extra["balanced_accuracy"], 4),
    "val_macro_f1":  round(best_macro_f1, 4),
    "val_bal_acc":   round(best_bal_acc, 4),
    "balancing_strategy": BALANCING_STRATEGY,
    "decision_thresholds": best_thresholds,
    "model_path":    BEST_MODEL_PATH,
    "available_models": {
        name: info["path"] for name, info in trained_full_pipelines.items()
    },
    "saved_at":      datetime.datetime.utcnow().isoformat(),
    "spark_version": spark.version
}

best_model_doc = stringify_keys(best_model_doc)
db["best_model_info"].insert_one(best_model_doc)
print("✅ Metadata du meilleur modèle sauvegardée (best_model_info)")

client.close()


# ============================================================
# 12. FIN
# ============================================================

train_df.unpersist()
val_df.unpersist()
test_df.unpersist()

spark.stop()
print("\n" + "="*70)
print("✅ PIPELINE COMPLET TERMINE AVEC SUCCES")
print("="*70)
print(f"🏆 Meilleur modèle : {best_name}")
print(f"   Macro-F1 (test)      : {best_test_extra['macro_f1']:.4f}")
print(f"   Balanced-Acc (test)  : {best_test_extra['balanced_accuracy']:.4f}")
print(f"   Accuracy (test)      : {best_accuracy:.4f}")
print("="*70)

