"""
DAG Monitoring — toutes les heures
Vérifie que le pipeline tourne bien et alerte en cas de problème
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
from datetime import timedelta, datetime
import logging

default_args = {
    'owner':  'equipe_iasd',
    'retries': 1,
    'retry_delay': timedelta(minutes=2),
}

dag = DAG(
    dag_id='amazon_reviews_monitoring',
    description='Surveillance horaire du pipeline',
    default_args=default_args,
    schedule_interval='0 * * * *',    # chaque heure
    start_date=days_ago(1),
    catchup=False,
    tags=['monitoring', 'alertes'],
)

def surveiller_pipeline(**context):
    """
    Vérifie :
    1. MongoDB accessible et contient des données récentes
    2. Kafka topic existe
    3. Alerte si aucune prédiction depuis >1h
    """
    from pymongo import MongoClient
    from kafka import KafkaAdminClient
    from kafka.errors import KafkaError
    
    alertes = []
    
    # ── Vérification MongoDB ──────────────────────────────────────────────────
    try:
        client = MongoClient("mongodb://mongodb:27017/", serverSelectionTimeoutMS=5000)
        client.server_info()  # lève une exception si MongoDB est down
        db = client["amazon_reviews"]
        
        total = db["live_predictions"].count_documents({})
        logging.info(f"MongoDB OK : {total} prédictions totales")
        
        # Vérifier les prédictions de la dernière heure
        une_heure = datetime.now().timestamp() - 3600
        recentes = db["live_predictions"].count_documents({
            "timestamp": {"$gte": datetime.fromtimestamp(une_heure).isoformat()}
        })
        
        if recentes == 0:
            alertes.append("ALERTE : Aucune prédiction dans MongoDB depuis 1 heure")
        else:
            logging.info(f"{recentes} prédictions dans la dernière heure — OK")
        
        client.close()
        
    except Exception as e:
        alertes.append(f"CRITIQUE : MongoDB inaccessible — {e}")
    
    # ── Vérification Kafka ────────────────────────────────────────────────────
    try:
        admin = KafkaAdminClient(bootstrap_servers=['kafka:29092'])
        topics = admin.list_topics()
        
        if 'amazon-reviews' not in topics:
            alertes.append("ALERTE : Topic Kafka 'amazon-reviews' introuvable")
        else:
            logging.info("Kafka OK : topic 'amazon-reviews' présent")
        
        admin.close()
        
    except KafkaError as e:
        alertes.append(f"CRITIQUE : Kafka inaccessible — {e}")
    
    # ── Rapport ───────────────────────────────────────────────────────────────
    if alertes:
        message = "\n".join(alertes)
        logging.error(f"PROBLÈMES DÉTECTÉS :\n{message}")
        raise RuntimeError(f"Monitoring a détecté {len(alertes)} problème(s):\n{message}")
    else:
        logging.info("Monitoring OK — tous les services fonctionnent normalement")
    
    return "OK"

monitoring_task = PythonOperator(
    task_id='surveiller_pipeline',
    python_callable=surveiller_pipeline,
    dag=dag,
)