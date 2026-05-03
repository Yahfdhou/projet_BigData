"""
DAG Principal Simplifié - Amazon Reviews Pipeline
Version corrigée et plus stable
"""


from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.dates import days_ago
from datetime import timedelta
import os
import logging

from pymongo import MongoClient
import time
from airflow.exceptions import AirflowException
from airflow.models import Variable


default_args = {
    'owner': 'equipe_iasd',
    'depends_on_past': False,
    'email_on_failure': True,
    'email': ['votre@email.com'],
    'retries': 3,
    'retry_delay': timedelta(minutes=5),
    'execution_timeout': timedelta(hours=2),
}

dag = DAG(
    dag_id='amazon_reviews_pipeline',
    description='Pipeline Amazon Reviews - Version Simplifiée et Stable',
    default_args=default_args,
    schedule_interval="*/7 * * * *",   # ⬅️ toutes les 7 minutes
    start_date=days_ago(1),
    catchup=False,
    tags=['big-data', 'kafka', 'spark', 'ml'],
)
# ==================== TÂCHES ====================

start = DummyOperator(task_id='start', dag=dag)

# 1. Vérifier que le fichier CSV existe
def verifier_csv(**context):
    csv_path = '/data/Reviews.csv'
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"ERREUR: {csv_path} introuvable !")
    
    size_mb = os.path.getsize(csv_path) / (1024 * 1024)
    logging.info(f"✅ CSV trouvé : {csv_path} ({size_mb:.1f} MB)")
    context['ti'].xcom_push(key='csv_size_mb', value=round(size_mb, 1))

verifier_csv_task = PythonOperator(
    task_id='verifier_csv',
    python_callable=verifier_csv,
    dag=dag,
)

# 2. Créer le topic Kafka
creer_topic = BashOperator(
    task_id='creer_topic_kafka',
    bash_command="""
        echo "Création du topic Kafka..."
        docker exec kafka kafka-topics --list --bootstrap-server kafka:29092 | grep -q "amazon-reviews" || \
        docker exec kafka kafka-topics --create --topic amazon-reviews \
            --bootstrap-server kafka:29092 --partitions 3 --replication-factor 1
        echo "✅ Topic amazon-reviews prêt"
    """,
    dag=dag,
)

# 3. Entraîner le modèle (version simplifiée)
entrainer_modele = BashOperator(
    task_id='entrainer_modele',
    bash_command="""
        echo "🚀 Lancement de l'entraînement Spark ML..."
        docker exec spark spark-submit \
            --master spark://spark:7077 \
            --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.0 \
            --executor-memory 2g \
            /spark_scripts/train_model.py
        echo "✅ Entraînement terminé"
    """,
    execution_timeout=timedelta(minutes=30),
    dag=dag,
)

# 4. Lancer le Producer Kafka (correction importante)
lancer_producer = BashOperator(
    task_id='lancer_kafka_producer',
    bash_command="""
        echo "🚀 Lancement du Kafka Producer..."
        # Tuer l'ancien processus s'il existe
        docker exec spark pkill -f producer.py || true
        sleep 2
        
        # Lancer en arrière-plan
        docker exec -d spark python /kafka_scripts/producer.py
        
        echo "✅ Producer lancé en arrière-plan"
        sleep 8
        echo "Vérification que le producer tourne..."
        docker exec spark ps aux | grep producer.py || echo "⚠️ Attention : producer non visible"
    """,
    dag=dag,
)

# 5. Démarrer le Streaming
demarrer_streaming = BashOperator(
    task_id='demarrer_spark_streaming',
    bash_command="""
        echo "🚀 Démarrage de Spark Streaming..."
        docker exec spark pkill -f spark_streaming.py || true
        sleep 3
        
        docker exec -d spark spark-submit \
            --master spark://spark:7077 \
            --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.0 \
            --executor-memory 2g \
            /spark_scripts/spark_streaming.py
        
        echo "✅ Spark Streaming lancé"
        sleep 10
    """,
    dag=dag,
)

# 6. Vérifier MongoDB
from pymongo import MongoClient
import time
from airflow.exceptions import AirflowException
from airflow.models import Variable

def verifier_mongodb(**context):
    client = None
    try:
        # Récupération du timeout configurable via Airflow Variable
        timeout_minutes = int(Variable.get(
            "MONGODB_CHECK_TIMEOUT_MINUTES", 
            default_var=7
        ))
        
        # Calcul du nombre de tentatives (vérification toutes les 10 secondes)
        max_attempts = timeout_minutes * 6
        
        client = MongoClient(
            "mongodb://mongodb:27017/",
            serverSelectionTimeoutMS=10000
        )
        db = client["amazon_reviews"]
        
        print(f"🚀 Vérification MongoDB démarrée - Timeout configuré : {timeout_minutes} minutes "
              f"({max_attempts} tentatives)")
        
        for i in range(max_attempts):
            count = db["streaming_predictions"].count_documents({})
            
            print(f"[{i+1}/{max_attempts}] Prédictions dans MongoDB : {count}")
            
            if count > 0:
                print("✅ Données bien reçues dans MongoDB")
                # Push vers XCom
                ti = context.get('ti')
                if ti:
                    ti.xcom_push(key='nb_predictions', value=count)
                return count
            
            # Log du temps restant toutes les 60 secondes (6 tentatives)
            if (i + 1) % 6 == 0:
                temps_ecoule_min = (i + 1) * 10 // 60
                temps_restant_min = timeout_minutes - temps_ecoule_min
                print(f"⏳ Temps écoulé : {temps_ecoule_min} min | Temps restant : {temps_restant_min} min")
            
            time.sleep(10)
        
        # Si on arrive ici → Timeout
        raise AirflowException(
            f"❌ Aucune donnée reçue dans MongoDB après {timeout_minutes} minutes "
            f"({max_attempts} tentatives). Dernier count = {count}"
        )
   
    except ValueError as ve:
        # Cas où la variable Airflow n'est pas un nombre valide
        raise AirflowException(f"❌ Erreur de configuration : MONGODB_CHECK_TIMEOUT_MINUTES doit être un nombre entier. {ve}")
    
    except Exception as e:
        print(f"❌ Erreur lors de la vérification MongoDB : {e}")
        raise
    finally:
        if client:
            client.close()
    raise TimeoutError("❌ Aucune donnée reçue dans MongoDB après 2 minutes")

verifier_mongodb_task = PythonOperator(
    task_id='verifier_mongodb',
    python_callable=verifier_mongodb,
    dag=dag,
    email_on_failure=False,      # ← Important
    email_on_retry=False,        # ← Important
    # email=[]                   # tu peux aussi le laisser vide
)

end = DummyOperator(task_id='end', dag=dag, trigger_rule='all_done')

# ==================== DÉPENDANCES ====================

start >> verifier_csv_task >> creer_topic >> entrainer_modele >> lancer_producer >> demarrer_streaming >> verifier_mongodb_task >> end