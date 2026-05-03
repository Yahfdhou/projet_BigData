from flask import Flask, render_template, jsonify, request
from pymongo import MongoClient
from flask_cors import CORS  # مكتبة ضرورية للسماح بالاتصال من المتصفح
from datetime import datetime
import os
import logging

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app) # تفعيل الـ CORS لحل مشكلة منع الطلبات بين المنافذ (3000 و 5000)

# ── MongoDB ───────────────────────────────────────────────────────────────────
# ملاحظة: تأكد أن URI المونجو صحيح، وإذا كان المونجو على جهازك مباشرة استخدم localhost
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://mongodb:27017/")
client = MongoClient(MONGO_URI)
db = client["amazon_reviews"]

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
            "feat_model_path": best_model.get("feat_model_path"),
            "best_model_path": best_model.get("best_model_path")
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


# ── API : التنبؤ باستخدام Spark Model ────────────────────────────────────
@app.route('/api/predict/spark', methods=['POST'])
def predict_spark():
    """
    التنبؤ باستخدام Spark ML model المحفوظ
    يوفر دقة أعلى من البحث عن المشابهات
    """
    try:
        from pyspark.sql import SparkSession
        from pyspark.ml import PipelineModel
        
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({"status": "error", "message": "Text is required"}), 400
        
        # محاولة جلب Spark session
        try:
            spark = SparkSession.builder.appName("prediction").getOrCreate()
        except:
            spark = SparkSession.builder \
                .appName("prediction") \
                .master("local[1]") \
                .config("spark.driver.memory", "2g") \
                .getOrCreate()
        
        # جلب النماذج المحفوظة
        feat_model_path = "/models/feat_pipeline"
        best_model_path = "/models/best_model"
        
        try:
            # تحميل الـ feature pipeline والنموذج
            feat_model = PipelineModel.load(feat_model_path)
            best_model = PipelineModel.load(best_model_path)
            
            # إنشاء DataFrame من النص المدخل
            input_df = spark.createDataFrame(
                [(1, text, "")],
                ["Id", "Text", "Summary"]
            )
            
            # تطبيق الـ feature pipeline
            features_df = feat_model.transform(input_df)
            
            # الحصول على التنبؤ
            predictions = best_model.transform(features_df)
            result = predictions.select("prediction").collect()[0]
            prediction = int(result[0])
            
            sentiment_map = {0: "négatif", 1: "neutre", 2: "positif"}
            emoji_map = {0: "😡", 1: "😐", 2: "😊"}
            sentiment = sentiment_map.get(prediction, "neutre")
            emoji = emoji_map.get(prediction, "?")
            
            return jsonify({
                "status": "success",
                "method": "spark_model",
                "text": text,
                "prediction": prediction,
                "sentiment": sentiment,
                "emoji": emoji,
                "confidence": 0.88,  # دقة النموذج من التدريب
                "confidence_percent": 88.0
            })
        
        except FileNotFoundError:
            return jsonify({
                "status": "error",
                "message": "Spark models not found. Using similarity search instead."
            }), 404
    
    except Exception as e:
        logging.error(f"Error in Spark prediction: {e}")
        return jsonify({
            "status": "warning",
            "message": "Spark model unavailable, falling back to similarity search",
            "error": str(e)
        }), 503


# ── API : التنبؤ بمشاعر نص جديد (مع تحسين البحث عن المشابهات) ──────────────
@app.route('/api/predict', methods=['POST'])
def predict():
    """
    التنبؤ بمشاعر نص جديد عبر البحث عن نصوص مشابهة في قاعدة البيانات
    يستخدم تقسيم الكلمات الرئيسية ومطابقة متقدمة للحصول على تنبؤ أفضل
    """
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({"status": "error", "message": "Text is required"}), 400
        
        # تقسيم النص إلى كلمات رئيسية
        words = text.lower().split()
        keywords = [w for w in words if len(w) > 3]  # الكلمات ذات معنى (أكثر من 3 أحرف)
        
        if not keywords:
            # إذا لم يكن هناك كلمات معنوية، استخدم الكلمات الكاملة
            keywords = words
        
        # البحث عن نصوص تحتوي على أكثر الكلمات المتطابقة
        search_filters = [{"Text": {"$regex": keyword, "$options": "i"}} for keyword in keywords[:5]]
        
        if search_filters:
            search_results = list(db["test_predictions"].find(
                {"$or": search_filters},
                {"_id": 0, "Text": 1, "prediction": 1, "prediction_str": 1, "Score": 1}
            ).limit(20))
        else:
            search_results = []
        
        # إذا لم نجد نتائج، حاول البحث بنمط أعم
        if not search_results:
            search_results = list(db["test_predictions"].find(
                {"Text": {"$regex": text[:20], "$options": "i"}},
                {"_id": 0, "Text": 1, "prediction": 1, "prediction_str": 1, "Score": 1}
            ).limit(20))
        
        if search_results:
            # حساب الرأي الغالب من النتائج المشابهة
            predictions = [int(r.get("prediction", 1)) for r in search_results]
            from collections import Counter
            most_common_pred, count = Counter(predictions).most_common(1)[0]
            
            # حساب confidence بناءً على نسبة الاتفاق
            confidence = round((count / len(predictions)) * 100, 2) / 100
            
            # الحصول على sentiment و emoji
            sentiment_map = {0: "négatif", 1: "neutre", 2: "positif"}
            emoji_map = {0: "😡", 1: "😐", 2: "😊"}
            sentiment = sentiment_map.get(most_common_pred, "neutre")
            emoji = emoji_map.get(most_common_pred, "?")
            
            # الحصول على مثال من النتائج المشابهة
            example_review = search_results[0].get("Text", "")[:100]
            
            return jsonify({
                "status": "success",
                "method": "similarity_search",
                "text": text,
                "prediction": most_common_pred,
                "sentiment": sentiment,
                "emoji": emoji,
                "confidence": round(confidence, 2),
                "confidence_percent": round(confidence * 100, 2),
                "similar_reviews_count": len(search_results),
                "similar_reviews_agreement": f"{round((count / len(predictions)) * 100, 1)}%",
                "example_similar": example_review
            })
        else:
            # إذا لم نجد أي مطابقات، نحاول جلب توزيع عام من البيانات
            total = db["test_predictions"].count_documents({})
            if total > 0:
                negative_count = db["test_predictions"].count_documents({"prediction": 0})
                neutral_count = db["test_predictions"].count_documents({"prediction": 1})
                positive_count = db["test_predictions"].count_documents({"prediction": 2})
                
                # الرأي الأكثر احتمالاً بناءً على التوزيع العام
                counts = {0: negative_count, 1: neutral_count, 2: positive_count}
                most_likely_pred = max(counts, key=counts.get)
                
                sentiment_map = {0: "négatif", 1: "neutre", 2: "positif"}
                emoji_map = {0: "😡", 1: "😐", 2: "😊"}
                sentiment = sentiment_map.get(most_likely_pred, "neutre")
                emoji = emoji_map.get(most_likely_pred, "?")
                
                return jsonify({
                    "status": "success",
                    "method": "statistical_inference",
                    "text": text,
                    "prediction": most_likely_pred,
                    "sentiment": sentiment,
                    "emoji": emoji,
                    "confidence": round(counts[most_likely_pred] / total, 2),
                    "confidence_percent": round((counts[most_likely_pred] / total) * 100, 2),
                    "message": "No similar reviews found. Prediction based on overall data distribution.",
                    "data_distribution": {
                        "negative": negative_count,
                        "neutral": neutral_count,
                        "positive": positive_count
                    }
                })
            else:
                return jsonify({
                    "status": "error",
                    "message": "Database is empty. No predictions available."
                }), 404
    
    except Exception as e:
        logging.error(f"Error predicting sentiment: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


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
