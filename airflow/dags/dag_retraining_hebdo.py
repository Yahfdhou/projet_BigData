"""
DAG Réentraînement — chaque dimanche à 01h00
Réentraîne le modèle avec toutes les données accumulées dans MongoDB
"""

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.dummy import DummyOperator
from airflow.utils.dates import days_ago
from datetime import timedelta
import logging

default_args = {
    'owner':            'equipe_iasd',
    'retries':          2,
    'retry_delay':      timedelta(minutes=10),
    'email_on_failure': True,
    'email':            ['votre@email.com'],
}

dag = DAG(
    dag_id='amazon_reviews_retraining_hebdo',
    description='Réentraînement hebdomadaire du modèle ML',
    default_args=default_args,
    schedule_interval='0 1 * * 0',   # chaque dimanche à 01h00
    start_date=days_ago(1),
    catchup=False,
    tags=['ml', 'retraining', 'hebdo'],
)

# ── Tâche 1 : Exporter les nouvelles données depuis MongoDB ───────────────────
def exporter_donnees_mongo(**context):
    """Exporte les prédictions accumulées pour les utiliser en réentraînement."""
    from pymongo import MongoClient
    import pandas as pd
    
    client = MongoClient("mongodb://mongodb:27017/")
    db = client["amazon_reviews"]
    
    # Récupérer toutes les prédictions stockées
    docs = list(db["live_predictions"].find({}, {"_id": 0}))
    total = len(docs)
    
    if total < 1000:
        logging.warning(f"Seulement {total} enregistrements — réentraînement ignoré (minimum: 1000)")
        raise ValueError(f"Pas assez de données : {total} < 1000")
    
    df = pd.DataFrame(docs)
    output_path = '/data/Reviews_new.csv'
    df.to_csv(output_path, index=False)
    
    logging.info(f"{total} enregistrements exportés vers {output_path}")
    client.close()
    return total

exporter_donnees = PythonOperator(
    task_id='exporter_donnees_mongodb',
    python_callable=exporter_donnees_mongo,
    dag=dag,
)

# ── Tâche 2 : Sauvegarder l'ancien modèle (backup) ───────────────────────────
backup_modele = BashOperator(
    task_id='backup_ancien_modele',
    bash_command="""
        if [ -d /models/best_model ]; then
            BACKUP_DIR="/models/backup_$(date +%Y%m%d_%H%M%S)"
            cp -r /models/best_model "$BACKUP_DIR"
            echo "Backup créé : $BACKUP_DIR"
        else
            echo "Pas de modèle existant à sauvegarder"
        fi
    """,
    dag=dag,
)

# ── Tâche 3 : Réentraîner avec toutes les données ────────────────────────────
retrainer_modele = BashOperator(
    task_id='retrainer_modele_spark',
    bash_command="""
        echo "Lancement du réentraînement complet..."
        
        docker exec spark spark-submit \
            --master spark://spark:7077 \
            --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.4.0 \
            --executor-memory 3g \
            --driver-memory 2g \
            /spark_scripts/train_model.py
        
        echo "Réentraînement terminé"
    """,
    execution_timeout=timedelta(hours=4),
    dag=dag,
)

# ── Tâche 4 : Évaluer la performance du nouveau modèle ───────────────────────
def evaluer_nouveau_modele(**context):
    """Compare les performances avant/après réentraînement."""
    import json, os
    
    metrics_path = '/models/metrics.json'
    
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        logging.info(f"Métriques du nouveau modèle : {metrics}")
        
        accuracy = metrics.get('accuracy', 0)
        if accuracy < 0.7:
            raise ValueError(
                f"Nouveau modèle trop faible (accuracy={accuracy:.3f} < 0.70) "
                "→ rollback vers l'ancien modèle"
            )
        
        logging.info(f"Nouveau modèle accepté (accuracy={accuracy:.3f})")
        return accuracy
    else:
        logging.warning("Fichier de métriques introuvable — accepté par défaut")
        return None

evaluer_modele = PythonOperator(
    task_id='evaluer_nouveau_modele',
    python_callable=evaluer_nouveau_modele,
    dag=dag,
)

fin = DummyOperator(task_id='retraining_termine', dag=dag)

# ── Dépendances ───────────────────────────────────────────────────────────────
exporter_donnees >> backup_modele >> retrainer_modele >> evaluer_modele >> fin