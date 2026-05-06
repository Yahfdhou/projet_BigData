from flask import Flask, render_template, jsonify, request, g
from pymongo import MongoClient
from flask_cors import CORS  # مكتبة ضرورية للسماح بالاتصال من المتصفح
from datetime import datetime, timedelta, timezone
import os
import logging
import re
import math
import base64
import hashlib
import hmac
import json
import threading
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
from bson import ObjectId

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app) # تفعيل الـ CORS لحل مشكلة منع الطلبات بين المنافذ (3000 و 5000)

# ── MongoDB ───────────────────────────────────────────────────────────────────
# ملاحظة: تأكد أن URI المونجو صحيح، وإذا كان المونجو على جهازك مباشرة استخدم localhost
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://mongodb:27017/")
client = MongoClient(MONGO_URI)
db = client["amazon_reviews"]

JWT_SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "dev-jwt-secret-change-me")
JWT_ACCESS_TOKEN_EXPIRES_MINUTES = int(os.environ.get("JWT_ACCESS_TOKEN_EXPIRES_MINUTES", "1440"))
USERS_COLLECTION = db["users"]


def _ensure_user_indexes():
    try:
        USERS_COLLECTION.create_index("email_key", unique=True)
        USERS_COLLECTION.create_index("username_key", unique=True)
    except Exception as exc:
        logging.warning(f"Could not create user indexes: {exc}")


def _base64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("utf-8")


def _base64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _create_access_token(payload: dict) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    header_segment = _base64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_segment = _base64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_segment}.{payload_segment}".encode("utf-8")
    signature = hmac.new(JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    signature_segment = _base64url_encode(signature)
    return f"{header_segment}.{payload_segment}.{signature_segment}"


def _decode_access_token(token: str) -> dict:
    try:
        header_segment, payload_segment, signature_segment = token.split(".")
    except ValueError as exc:
        raise ValueError("Invalid token format") from exc

    signing_input = f"{header_segment}.{payload_segment}".encode("utf-8")
    expected_signature = hmac.new(JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    provided_signature = _base64url_decode(signature_segment)
    if not hmac.compare_digest(expected_signature, provided_signature):
        raise ValueError("Invalid token signature")

    payload = json.loads(_base64url_decode(payload_segment).decode("utf-8"))
    exp = payload.get("exp")
    if exp is not None and datetime.now(timezone.utc).timestamp() > float(exp):
        raise ValueError("Token has expired")
    return payload


def _get_bearer_token():
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header.split(" ", 1)[1].strip()
    return token or None


def _format_datetime(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    return value


def _serialize_user(document):
    if not document:
        return None

    return {
        "id": str(document.get("_id")) if document.get("_id") is not None else None,
        "username": document.get("username"),
        "email": document.get("email"),
        "full_name": document.get("full_name"),
        "role": document.get("role", "user"),
        "is_active": document.get("is_active", True),
        "created_at": _format_datetime(document.get("created_at")),
        "updated_at": _format_datetime(document.get("updated_at")),
        "last_login": _format_datetime(document.get("last_login")),
    }


def _issue_access_token(user_document):
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=JWT_ACCESS_TOKEN_EXPIRES_MINUTES)
    payload = {
        "sub": str(user_document["_id"]),
        "email": user_document.get("email"),
        "username": user_document.get("username"),
        "role": user_document.get("role", "user"),
        "type": "access",
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    return _create_access_token(payload), expires_at


def _get_current_user_from_token():
    token = _get_bearer_token()
    if not token:
        return None, (jsonify({"status": "error", "message": "Authorization header is required"}), 401)

    try:
        payload = _decode_access_token(token)
    except (ValueError, json.JSONDecodeError) as exc:
        return None, (jsonify({"status": "error", "message": "Invalid or expired token", "error": str(exc)}), 401)

    if payload.get("type") != "access":
        return None, (jsonify({"status": "error", "message": "Invalid token type"}), 401)

    try:
        user_id = ObjectId(payload.get("sub"))
    except Exception:
        return None, (jsonify({"status": "error", "message": "Invalid token subject"}), 401)

    user = USERS_COLLECTION.find_one({"_id": user_id, "is_active": True})
    if not user:
        return None, (jsonify({"status": "error", "message": "User not found or inactive"}), 401)

    g.current_user = user
    return user, None


def require_access_token(view_function):
    @wraps(view_function)
    def wrapper(*args, **kwargs):
        user, error_response = _get_current_user_from_token()
        if error_response:
            return error_response
        return view_function(*args, **kwargs)

    return wrapper

# ── Spark model inference runtime ─────────────────────────────────────────────
SPARK_MODELS_ROOT = "/models/trained_pipelines"
SUPPORTED_MODELS = ["LogisticRegression_Weighted", "NaiveBayes"]
_spark_session = None
_model_cache = {}
_spark_lock = threading.Lock()

NEGATION_WORDS = {
    'not', 'no', 'never', 'neither', 'nor', 'none',
    "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent",
    "cant", "cannot", "couldnt", "wont", "wouldnt", "shouldnt",
    "havent", "hasnt", "hadnt", "mustnt", "mightn", "neednt",
    'ain', 'aren', 'couldn', 'didn', 'doesn', 'hadn', 'hasn',
    'haven', 'isn', 'mightn', 'mustn', 'needn', 'shan', 'shouldn',
    'wasn', 'weren', 'won', 'wouldn'
}


def _get_custom_stopwords():
    from pyspark.ml.feature import StopWordsRemover

    return list(set(StopWordsRemover.loadDefaultStopWords("english")) - NEGATION_WORDS)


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
    return "LogisticRegression_Weighted"


def _load_pipeline_model(model_name: str):
    if model_name in _model_cache:
        return _model_cache[model_name]

    from pyspark.ml import PipelineModel

    model_path = f"{SPARK_MODELS_ROOT}/{model_name}"
    model = PipelineModel.load(model_path)
    _model_cache[model_name] = model
    return model


def _prepare_inference_frame(spark, text: str, summary: str):
    from pyspark.ml.feature import NGram, RegexTokenizer, StopWordsRemover
    from pyspark.sql import functions as F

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
        "exclamation_count": float(text.count("!")),
        "question_count": float(text.count("?")),
        "upper_ratio": float(sum(1 for ch in text if ch.isupper()) / (len(text) + 1)),
    }

    input_df = spark.createDataFrame([row])

    stopwords = _get_custom_stopwords()
    tok_text = RegexTokenizer(inputCol="clean_text", outputCol="words_text", pattern="\\W")
    sw_text = StopWordsRemover(inputCol="words_text", outputCol="filtered_text", stopWords=stopwords)
    ngram_text = NGram(n=2, inputCol="filtered_text", outputCol="bigrams_text")

    tok_sum = RegexTokenizer(inputCol="clean_summary", outputCol="words_sum", pattern="\\W")
    sw_sum = StopWordsRemover(inputCol="words_sum", outputCol="filtered_sum", stopWords=stopwords)
    ngram_sum = NGram(n=2, inputCol="filtered_sum", outputCol="bigrams_sum")

    prepared_df = tok_text.transform(input_df)
    prepared_df = sw_text.transform(prepared_df)
    prepared_df = ngram_text.transform(prepared_df)
    prepared_df = tok_sum.transform(prepared_df)
    prepared_df = sw_sum.transform(prepared_df)
    prepared_df = ngram_sum.transform(prepared_df)

    prepared_df = prepared_df.withColumn("combined_text", F.concat(F.col("filtered_text"), F.col("bigrams_text")))
    prepared_df = prepared_df.withColumn("combined_sum", F.concat(F.col("filtered_sum"), F.col("bigrams_sum")))

    return prepared_df


def _predict_with_selected_model(text: str, summary: str, model_name: str):
    spark = _get_spark_session()
    model = _load_pipeline_model(model_name)

    input_df = _prepare_inference_frame(spark, text, summary)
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


# ── API : authentication ─────────────────────────────────────────────────────
@app.route('/api/auth/register', methods=['POST'])
def api_register():
    try:
        payload = request.get_json(silent=True) or {}
        username = (payload.get("username") or "").strip()
        email = (payload.get("email") or "").strip().lower()
        password = payload.get("password") or ""
        full_name = (payload.get("full_name") or "").strip() or None

        _ensure_user_indexes()

        if not username:
            return jsonify({"status": "error", "message": "username is required"}), 400
        if not email or not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
            return jsonify({"status": "error", "message": "valid email is required"}), 400
        if not password or len(password) < 6:
            return jsonify({"status": "error", "message": "password must be at least 6 characters"}), 400

        username_key = username.lower()
        email_key = email.lower()

        existing_user = USERS_COLLECTION.find_one({
            "$or": [
                {"email_key": email_key},
                {"username_key": username_key},
            ]
        })
        if existing_user:
            return jsonify({
                "status": "error",
                "message": "username or email already exists"
            }), 409

        now = datetime.now(timezone.utc)
        user_document = {
            "username": username,
            "username_key": username_key,
            "email": email,
            "email_key": email_key,
            "password_hash": generate_password_hash(password),
            "full_name": full_name,
            "role": "user",
            "is_active": True,
            "created_at": now,
            "updated_at": now,
            "last_login": None,
        }

        inserted = USERS_COLLECTION.insert_one(user_document)
        created_user = USERS_COLLECTION.find_one({"_id": inserted.inserted_id})
        access_token, expires_at = _issue_access_token(created_user)

        return jsonify({
            "status": "success",
            "message": "user registered successfully",
            "token_type": "Bearer",
            "access_token": access_token,
            "expires_at": expires_at.isoformat(),
            "user": _serialize_user(created_user),
        }), 201
    except Exception as e:
        logging.error(f"Error registering user: {e}")
        return jsonify({"status": "error", "message": "registration failed", "error": str(e)}), 500


@app.route('/api/auth/login', methods=['POST'])
def api_login():
    try:
        payload = request.get_json(silent=True) or {}
        identifier = (payload.get("identifier") or payload.get("email") or payload.get("username") or "").strip()
        password = payload.get("password") or ""

        if not identifier:
            return jsonify({"status": "error", "message": "identifier is required"}), 400
        if not password:
            return jsonify({"status": "error", "message": "password is required"}), 400

        identifier_key = identifier.lower()
        user = USERS_COLLECTION.find_one({
            "$or": [
                {"email_key": identifier_key},
                {"username_key": identifier_key},
            ]
        })

        if not user or not check_password_hash(user.get("password_hash", ""), password):
            return jsonify({"status": "error", "message": "invalid credentials"}), 401

        now = datetime.now(timezone.utc)
        USERS_COLLECTION.update_one(
            {"_id": user["_id"]},
            {"$set": {"last_login": now, "updated_at": now}}
        )
        user = USERS_COLLECTION.find_one({"_id": user["_id"]})
        access_token, expires_at = _issue_access_token(user)

        return jsonify({
            "status": "success",
            "message": "login successful",
            "token_type": "Bearer",
            "access_token": access_token,
            "expires_at": expires_at.isoformat(),
            "user": _serialize_user(user),
        }), 200
    except Exception as e:
        logging.error(f"Error logging in user: {e}")
        return jsonify({"status": "error", "message": "login failed", "error": str(e)}), 500


@app.route('/api/auth/me', methods=['GET'])
@require_access_token
def api_me():
    return jsonify({
        "status": "success",
        "user": _serialize_user(getattr(g, "current_user", None)),
    })


@app.route('/api/users', methods=['GET'])
@require_access_token
def api_users():
    try:
        limit = request.args.get("limit", default=100, type=int)
        if limit < 1:
            limit = 1
        if limit > 500:
            limit = 500

        users = list(USERS_COLLECTION.find(
            {},
            {
                "password_hash": 0,
                "username_key": 0,
                "email_key": 0,
            }
        ).sort("created_at", -1).limit(limit))

        return jsonify({
            "status": "success",
            "count": len(users),
            "users": [_serialize_user(user) for user in users],
        })
    except Exception as e:
        logging.error(f"Error fetching users: {e}")
        return jsonify({"status": "error", "message": "could not fetch users", "error": str(e)}), 500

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
@app.route('/predict', methods=['POST'])
@app.route('/predict/', methods=['POST'])
@app.route('/api/predict/spark', methods=['POST'])
@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Predict sentiment with a selected trained model.
    Accepted model_name: LogisticRegression_Weighted | NaiveBayes | auto.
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
