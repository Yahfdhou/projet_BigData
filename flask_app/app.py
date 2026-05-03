from flask import Flask, render_template, jsonify, request
from pymongo import MongoClient
from flask_cors import CORS  # مكتبة ضرورية للسماح بالاتصال من المتصفح
from datetime import datetime
import os
import logging
import re
import math
import threading

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app) # تفعيل الـ CORS لحل مشكلة منع الطلبات بين المنافذ (3000 و 5000)

# ── MongoDB ───────────────────────────────────────────────────────────────────
# ملاحظة: تأكد أن URI المونجو صحيح، وإذا كان المونجو على جهازك مباشرة استخدم localhost
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://mongodb:27017/")
client = MongoClient(MONGO_URI)
db = client["amazon_reviews"]

# ── Spark model inference runtime ─────────────────────────────────────────────
SPARK_MODELS_ROOT = "/models/trained_pipelines"
SUPPORTED_MODELS = ["LogisticRegression", "LinearSVC_OvR"]
_spark_session = None
_model_cache = {}
_spark_lock = threading.Lock()


def _clean_for_inference(text: str) -> str:
    """Lightweight cleaning aligned with training expectations."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _get_spark_session():
    global _spark_session
    with _spark_lock:
        if _spark_session is None:
            from pyspark.sql import SparkSession
            _spark_session = (
                SparkSession.builder
                .appName("flask_model_inference")
                .master("local[1]")
                .config("spark.driver.memory", "2g")
                .config("spark.sql.shuffle.partitions", "2")
                .getOrCreate()
            )
            _spark_session.sparkContext.setLogLevel("ERROR")
    return _spark_session


def _resolve_model_name(requested_model: str) -> str:
    if requested_model and requested_model in SUPPORTED_MODELS:
        return requested_model
    best = db["best_model_info"].find_one({}, {"_id": 0, "model_name": 1}) or {}
    best_name = best.get("model_name")
    if best_name in SUPPORTED_MODELS:
        return best_name
    return "LogisticRegression"


def _load_pipeline_model(model_name: str):
    if model_name in _model_cache:
        return _model_cache[model_name]

    from pyspark.ml import PipelineModel

    model_path = f"{SPARK_MODELS_ROOT}/{model_name}"
    model = PipelineModel.load(model_path)
    _model_cache[model_name] = model
    return model


def _predict_with_selected_model(text: str, summary: str, model_name: str):
    spark = _get_spark_session()
    model = _load_pipeline_model(model_name)

    clean_text = _clean_for_inference(text)
    clean_summary = _clean_for_inference(summary)
    now = datetime.utcnow()

    row = {
        "Id": 0,
        "ProductId": "",
        "UserId": "",
        "Score": 3,
        "Summary": summary,
        "Text": text,
        "Time": int(now.timestamp()),
        "HelpfulnessNumerator": 0,
        "HelpfulnessDenominator": 0,
        "label": 1.0,
        "clean_text": clean_text,
        "clean_summary": clean_summary,
        "helpfulness_ratio": 0.0,
        "year": float(now.year),
        "month": float(now.month),
        "dayofweek": float(((now.weekday() + 1) % 7) + 1),
        "text_length": float(len(text)),
        "summary_length": float(len(summary)),
        "word_count": float(len(text.split())),
    }

    input_df = spark.createDataFrame([row])
    pred_df = model.transform(input_df)
    pred_row = pred_df.select("prediction", "probability", "rawPrediction").collect()[0]

    prediction = int(pred_row["prediction"])
    confidence = None

    prob = pred_row["probability"]
    if prob is not None:
        vals = list(prob)
        confidence = float(max(vals))
    else:
        raw = pred_row["rawPrediction"]
        if raw is not None:
            raw_vals = list(raw)
            if len(raw_vals) > 1:
                sorted_vals = sorted(raw_vals)
                margin = sorted_vals[-1] - sorted_vals[-2]
                confidence = 1.0 / (1.0 + math.exp(-margin))

    if confidence is None:
        confidence = 0.5

    return prediction, round(float(confidence), 4)

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/online')
def online():
    return render_template('online.html')

@app.route('/offline')
def offline():
    return render_template('offline.html')

# ── API : dernières prédictions streaming ────────────────────────────────────
@app.route('/api/live')
def api_live():
    try:
        # السحب من جدول streaming_predictions
        docs = list(db["streaming_predictions"].find(
            {}, {"_id": 0, "text": 1, "score": 1, "prediction": 1, "summary": 1, "product_id": 1}
        ).sort("_id", -1).limit(20))
        
        for d in docs:
            # تحويل آمن للـ prediction لضمان العمل مع الـ Emoji
            p = int(float(d.get("prediction", 1)))
            d["sentiment"] = {0: "Négatif", 1: "Neutre", 2: "Positif"}.get(p, "?")
            d["emoji"]     = {0: "😡", 1: "😐", 2: "😊"}.get(p, "?")
        return jsonify(docs)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API : predictions grouped by date (للرسم البياني الشريطي) ──────────────────
@app.route('/api/predictions-by-date')
def predictions_by_date():
    try:
        # تحويل النص (string timestamp) إلى رقم ثم إلى تاريخ
        pipeline = [
            {
                "$addFields": {
                    "converted_date": {
                        "$toDate": { "$multiply": [{ "$toLong": "$time" }, 1000] }
                    }
                }
            },
            {
                "$group": {
                    "_id": { "$dateToString": { "format": "%Y-%m-%d", "date": "$converted_date" } },
                    "negative": { "$sum": { "$cond": [{ "$eq": ["$prediction", 0.0] }, 1, 0] } },
                    "neutral": { "$sum": { "$cond": [{ "$eq": ["$prediction", 1.0] }, 1, 0] } },
                    "positive": { "$sum": { "$cond": [{ "$eq": ["$prediction", 2.0] }, 1, 0] } }
                }
            },
            { "$sort": { "_id": 1 } }
        ]

        results = list(db["streaming_predictions"].aggregate(pipeline))
        data = [{
            "date": r["_id"],
            "negative": r.get("negative", 0),
            "neutral": r.get("neutral", 0),
            "positive": r.get("positive", 0),
            "total": r.get("negative", 0) + r.get("neutral", 0) + r.get("positive", 0)
        } for r in results]

        return jsonify({"predictions_by_date": data})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/predictions-by-month')
def predictions_by_month():
    try:
        pipeline = [
            {
                # تحويل حقل 'time' النصي إلى تاريخ فعلي
                "$addFields": {
                    "date_obj": { "$toDate": { "$multiply": [{ "$toLong": "$time" }, 1000] } }
                }
            },
            {
                # التجميع حسب الشهر والسنة
                "$group": {
                    "_id": {
                        "year": { "$year": "$date_obj" },
                        "month": { "$month": "$date_obj" }
                    },
                    "negative": { "$sum": { "$cond": [{ "$eq": ["$prediction", 0.0] }, 1, 0] } },
                    "neutral": { "$sum": { "$cond": [{ "$eq": ["$prediction", 1.0] }, 1, 0] } },
                    "positive": { "$sum": { "$cond": [{ "$eq": ["$prediction", 2.0] }, 1, 0] } }
                }
            },
            { "$sort": { "_id.year": 1, "_id.month": 1 } } # الترتيب الزمني الصحيح
        ]

        results = list(db["streaming_predictions"].aggregate(pipeline))
        
        # تحويل النتائج لصيغة Sep-19, Oct-19...
        formatted_data = []
        months_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        
        for r in results:
            month_str = months_names[r["_id"]["month"] - 1]
            year_short = str(r["_id"]["year"])[2:] # يأخذ آخر رقمين من السنة
            label = f"{month_str}-{year_short}"
            
            formatted_data.append({
                "label": label,
                "negative": r.get("negative", 0),
                "neutral": r.get("neutral", 0),
                "positive": r.get("positive", 0)
            })

        return jsonify(formatted_data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── API : product scoring (للرسم البياني الدائري) ──────────────────────────────
@app.route('/api/product-scoring/<product_id>')
def product_scoring(product_id):
    try:
        total = db["streaming_predictions"].count_documents({"product_id": product_id})
        positive = db["streaming_predictions"].count_documents({"product_id": product_id, "prediction": 2.0})
        neutral = db["streaming_predictions"].count_documents({"product_id": product_id, "prediction": 1.0})
        negative = db["streaming_predictions"].count_documents({"product_id": product_id, "prediction": 0.0})

        # average score (if `score` field exists)
        cursor = db["streaming_predictions"].find({"product_id": product_id}, {"_id": 0, "score": 1})
        scores = [c.get("score", 0) for c in cursor]
        avg_score = round((sum(scores) / len(scores)) if scores else 0, 2)

        return jsonify({
            "product_id": product_id,
            "total_reviews": total,
            "sentiments": {"positive": positive, "neutral": neutral, "negative": negative},
            "percentages": {
                "positive": round((positive / total * 100) if total > 0 else 0, 2),
                "neutral": round((neutral / total * 100) if total > 0 else 0, 2),
                "negative": round((negative / total * 100) if total > 0 else 0, 2)
            },
            "average_score": avg_score
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── API : جلب جميع المعرفات الفريدة للمنتجات ──────────────────────────────────
@app.route('/api/products')
def get_products():
    try:
        # جلب قائمة بكل المعرفات الفريدة للمنتجات من قاعدة البيانات
        products = db["streaming_predictions"].distinct("product_id")
        return jsonify(products)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API : stats globales ──────────────────────────────────────────────────────
@app.route('/api/stats')
def api_stats():
    # إحصائيات عامة
    streaming_count = db["streaming_predictions"].count_documents({})
    # ملاحظة: إذا كان جدول test_predictions فارغاً، ستظهر الأرقام 0
    positifs = db["streaming_predictions"].count_documents({"prediction": 2.0})
    neutres  = db["streaming_predictions"].count_documents({"prediction": 1.0})
    negatifs = db["streaming_predictions"].count_documents({"prediction": 0.0})
    
    return jsonify({
        "total": streaming_count,
        "positifs": positifs,
        "neutres": neutres,
        "negatifs": negatifs,
        "streaming": streaming_count
    })

# ── API : prédictions offline (Modified to use streaming_predictions) ──────────
@app.route('/api/offline')
def api_offline():
    try:
        # تم التعديل للسحب من streaming_predictions بدلاً من test_predictions
        # وتوحيد حالة الأحرف (text وليس Text) لتوافق الـ Frontend
        docs = list(db["streaming_predictions"].find(
            {}, {"_id": 0, "text": 1, "score": 1, "prediction": 1, "summary": 1}
        ).limit(100))
        
        for d in docs:
            # تحويل آمن للبيانات
            p_raw = d.get("prediction", 1)
            p = int(float(p_raw)) if p_raw is not None else 1
            
            d["sentiment"] = {0: "Négatif", 1: "Neutre", 2: "Positif"}.get(p, "?")
            d["emoji"]     = {0: "😡", 1: "😐", 2: "😊"}.get(p, "?")
            
        return jsonify(docs)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── API : sentiments complet (distribution + derniers avis) ──────────────────
@app.route('/api/sentiments')
def api_sentiments():
    try:
        # Statistiques globales
        total = db["streaming_predictions"].count_documents({})
        positifs = db["streaming_predictions"].count_documents({"prediction": 2.0})
        neutres = db["streaming_predictions"].count_documents({"prediction": 1.0})
        negatifs = db["streaming_predictions"].count_documents({"prediction": 0.0})
        
        # Derniers avis avec sentiments
        recent = list(db["streaming_predictions"].find(
            {}, {"_id": 0, "text": 1, "score": 1, "prediction": 1, "summary": 1, "product_id": 1}
        ).sort("_id", -1).limit(50))
        
        for d in recent:
            p = int(float(d.get("prediction", 1)))
            d["sentiment"] = {0: "Négatif", 1: "Neutre", 2: "Positif"}.get(p, "?")
            d["emoji"] = {0: "😡", 1: "😐", 2: "😊"}.get(p, "?")
        
        return jsonify({
            "distribution": {
                "total": total,
                "positifs": positifs,
                "neutres": neutres,
                "negatifs": negatifs,
                "pourcentages": {
                    "positifs": round((positifs / total * 100) if total > 0 else 0, 2),
                    "neutres": round((neutres / total * 100) if total > 0 else 0, 2),
                    "negatifs": round((negatifs / total * 100) if total > 0 else 0, 2)
                }
            },
            "recent_reviews": recent
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ══════════════════════════════════════════════════════════════════════════════
# ── API : MODEL ENDPOINTS ─────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

# ── API : جلب مقاييس النموذج ──────────────────────────────────────────────────
@app.route('/api/model/metrics', methods=['GET'])
def model_metrics():
    """
    جلب مقاييس أداء النموذج من MongoDB
    """
    try:
        # جلب آخر metrics محفوظة
        best_model = db["best_model_info"].find_one()
        metrics = db["model_metrics"].find()
        
        metrics_list = []
        for m in metrics:
            metrics_list.append({
                "model_name": m.get("model_name"),
                "test_accuracy": m.get("test_accuracy"),
                "test_f1": m.get("test_f1"),
                "val_accuracy": m.get("val_accuracy"),
                "is_best": m.get("is_best", False),
                "trained_at": m.get("trained_at")
            })
        
        return jsonify({
            "status": "success",
            "best_model": {
                "name": best_model.get("model_name") if best_model else None,
                "accuracy": best_model.get("test_accuracy") if best_model else None,
                "f1_score": best_model.get("test_f1") if best_model else None,
                "saved_at": best_model.get("saved_at") if best_model else None
            },
            "all_models": metrics_list
        })
    except Exception as e:
        logging.error(f"Error fetching model metrics: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


# ── API : جلب معلومات النموذج ────────────────────────────────────────────────
@app.route('/api/model/info', methods=['GET'])
def model_info():
    """
    جلب معلومات النموذج الأفضل والبيانات الوصفية
    """
    try:
        best_model = db["best_model_info"].find_one()
        if not best_model:
            return jsonify({"status": "error", "message": "No model found"}), 404
        
        return jsonify({
            "status": "success",
            "model_name": best_model.get("model_name"),
            "accuracy": best_model.get("test_accuracy"),
            "f1_score": best_model.get("test_f1"),
            "spark_version": best_model.get("spark_version"),
            "saved_at": best_model.get("saved_at"),
            "model_path": best_model.get("model_path", "/models/best_model"),
            "available_models": best_model.get("available_models", {m: f"{SPARK_MODELS_ROOT}/{m}" for m in SUPPORTED_MODELS})
        })
    except Exception as e:
        logging.error(f"Error fetching model info: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


# ── API : جلب إحصائيات البيانات ──────────────────────────────────────────────
@app.route('/api/data/stats', methods=['GET'])
def data_stats():
    """
    جلب إحصائيات حول البيانات (عدد الصفوف، توزيع الفئات، إلخ)
    """
    try:
        # إحصائيات عامة من test_predictions
        total_predictions = db["test_predictions"].count_documents({})
        negative_count = db["test_predictions"].count_documents({"prediction": 0})
        neutral_count = db["test_predictions"].count_documents({"prediction": 1})
        positive_count = db["test_predictions"].count_documents({"prediction": 2})
        
        # حساب الدقة
        correct_predictions = db["test_predictions"].count_documents({"label": {"$eq": None}})
        
        return jsonify({
            "status": "success",
            "total_predictions": total_predictions,
            "class_distribution": {
                "negative": negative_count,
                "neutral": neutral_count,
                "positive": positive_count
            },
            "percentages": {
                "negative": round((negative_count / total_predictions * 100) if total_predictions > 0 else 0, 2),
                "neutral": round((neutral_count / total_predictions * 100) if total_predictions > 0 else 0, 2),
                "positive": round((positive_count / total_predictions * 100) if total_predictions > 0 else 0, 2)
            }
        })
    except Exception as e:
        logging.error(f"Error fetching data stats: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


# ── API : الحصول على نماذج من التنبؤات ──────────────────────────────────────
@app.route('/api/predictions/sample', methods=['GET'])
def predictions_sample():
    """
    جلب عينة عشوائية من التنبؤات مع التفاصيل الكاملة
    """
    try:
        limit = request.args.get('limit', default=50, type=int)
        if limit > 1000:
            limit = 1000  # حد أقصى 1000
        
        samples = list(db["test_predictions"].find(
            {}, 
            {
                "_id": 0, 
                "Id": 1, 
                "Text": 1, 
                "Summary": 1, 
                "Score": 1, 
                "label": 1, 
                "prediction": 1,
                "label_str": 1,
                "prediction_str": 1
            }
        ).limit(limit))
        
        return jsonify({
            "status": "success",
            "count": len(samples),
            "samples": samples
        })
    except Exception as e:
        logging.error(f"Error fetching predictions sample: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


# ── API : التنبؤ باستخدام نموذج محدد ────────────────────────────────────────
@app.route('/api/predict/spark', methods=['POST'])
@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict sentiment with a selected trained model.
    Accepted model_name: LogisticRegression | LinearSVC_OvR | auto.
    """
    try:
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or "").strip()
        summary = (payload.get("summary") or "").strip()
        requested_model = (payload.get("model_name") or payload.get("model") or "auto").strip()

        if not text:
            return jsonify({"status": "error", "message": "Text is required"}), 400

        if requested_model.lower() == "auto":
            model_name = _resolve_model_name(None)
        elif requested_model in SUPPORTED_MODELS:
            model_name = requested_model
        else:
            return jsonify({
                "status": "error",
                "message": "Invalid model_name",
                "available_models": SUPPORTED_MODELS + ["auto"]
            }), 400

        prediction, confidence = _predict_with_selected_model(text, summary, model_name)

        sentiment_map = {0: "négatif", 1: "neutre", 2: "positif"}
        emoji_map = {0: "😡", 1: "😐", 2: "😊"}

        return jsonify({
            "status": "success",
            "method": "spark_trained_model",
            "model_used": model_name,
            "text": text,
            "summary": summary,
            "prediction": prediction,
            "sentiment": sentiment_map.get(prediction, "neutre"),
            "emoji": emoji_map.get(prediction, "?"),
            "confidence": round(confidence, 4),
            "confidence_percent": round(confidence * 100, 2),
            "model_linked": True,
            "available_models": SUPPORTED_MODELS
        })
    except Exception as e:
        logging.error(f"Error predicting sentiment with trained model: {e}")
        return jsonify({
            "status": "error",
            "message": "Prediction failed. Ensure trained model files exist in /models/trained_pipelines/",
            "error": str(e),
            "model_linked": False,
            "available_models": SUPPORTED_MODELS
        }), 500


# ── API : جلب توزيع المشاعر الكامل ──────────────────────────────────────────
@app.route('/api/sentiments/distribution', methods=['GET'])
def sentiments_distribution():
    """
    جلب توزيع كامل للمشاعر مع تفاصيل إحصائية
    """
    try:
        total = db["test_predictions"].count_documents({})
        negative = db["test_predictions"].count_documents({"prediction": 0})
        neutral = db["test_predictions"].count_documents({"prediction": 1})
        positive = db["test_predictions"].count_documents({"prediction": 2})
        
        return jsonify({
            "status": "success",
            "total_reviews": total,
            "distribution": {
                "negative": {"count": negative, "percentage": round((negative/total*100) if total > 0 else 0, 2)},
                "neutral": {"count": neutral, "percentage": round((neutral/total*100) if total > 0 else 0, 2)},
                "positive": {"count": positive, "percentage": round((positive/total*100) if total > 0 else 0, 2)}
            },
            "emojis": {
                "negative": "😡",
                "neutral": "😐",
                "positive": "😊"
            }
        })
    except Exception as e:
        logging.error(f"Error getting sentiments distribution: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


# ── API : جلب أفضل التقييمات ───────────────────────────────────────────────
@app.route('/api/predictions/best', methods=['GET'])
def predictions_best():
    """
    جلب أفضل التقييمات الإيجابية
    """
    try:
        limit = request.args.get('limit', default=10, type=int)
        
        best_reviews = list(db["test_predictions"].find(
            {"prediction": 2},  # التنبؤات الإيجابية فقط
            {"_id": 0, "Text": 1, "Summary": 1, "Score": 1, "prediction_str": 1}
        ).sort("Score", -1).limit(limit))
        
        return jsonify({
            "status": "success",
            "count": len(best_reviews),
            "reviews": best_reviews
        })
    except Exception as e:
        logging.error(f"Error fetching best predictions: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


# ── API : جلب أسوأ التقييمات ───────────────────────────────────────────────
@app.route('/api/predictions/worst', methods=['GET'])
def predictions_worst():
    """
    جلب أسوأ التقييمات السلبية
    """
    try:
        limit = request.args.get('limit', default=10, type=int)
        
        worst_reviews = list(db["test_predictions"].find(
            {"prediction": 0},  # التنبؤات السلبية فقط
            {"_id": 0, "Text": 1, "Summary": 1, "Score": 1, "prediction_str": 1}
        ).sort("Score", 1).limit(limit))
        
        return jsonify({
            "status": "success",
            "count": len(worst_reviews),
            "reviews": worst_reviews
        })
    except Exception as e:
        logging.error(f"Error fetching worst predictions: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    # تشغيل السيرفر على بورت 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
