import pandas as pd
import json
import time
from kafka import KafkaProducer
from datetime import datetime

# ── Connexion Kafka ───────────────────────────────────────────────────────────
producer = KafkaProducer(
    bootstrap_servers=['kafka:29092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8'),
    key_serializer=lambda k: k.encode('utf-8') if k else None
)

TOPIC_NAME = "amazon-reviews"

print("✅ Kafka Producer connecté")
print(f"📤 Envoi des messages sur le topic : {TOPIC_NAME}")

# ── Lecture des données de test ───────────────────────────────────────────────
# On utilise les 10% de test pour simuler le flux temps réel
df = pd.read_csv("/data/Reviews.csv").sample(frac=0.1, random_state=42)
df = df.dropna(subset=["Score", "Text"])

print(f"📦 {len(df)} avis à envoyer...")

# ── Envoi ligne par ligne ─────────────────────────────────────────────────────
for idx, row in df.iterrows():
    message = {
        "id":          str(row.get("Id", idx)),
        "product_id":  str(row.get("ProductId", "")),
        "user_id":     str(row.get("UserId", "")),
        "score":       int(row.get("Score", 3)),
        "summary":     str(row.get("Summary", "")),
        "text":        str(row.get("Text", "")),
        "time":        int(row.get("Time", 0)),
        "timestamp":   datetime.now().isoformat()
    }
    
    producer.send(
        TOPIC_NAME,
        key=message["product_id"],
        value=message
    )
    
    print(f"📨 Envoyé → ID:{message['id']} | Score:{message['score']} | {message['text'][:60]}...")
    time.sleep(0.5)   # 1 avis toutes les 0.5 secondes

producer.flush()
print("✅ Tous les messages envoyés")