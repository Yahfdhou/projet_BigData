from flask import Flask, render_template, jsonify
from pymongo import MongoClient
from flask_cors import CORS  # مكتبة ضرورية للسماح بالاتصال من المتصفح
from datetime import datetime
import os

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

if __name__ == '__main__':
    # تشغيل السيرفر على بورت 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
