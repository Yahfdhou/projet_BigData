"""
Opérateur Airflow custom pour Spark.
Permet de soumettre des jobs PySpark de manière propre depuis les DAGs.
"""

from airflow.models import BaseOperator
from airflow.utils.decorators import apply_defaults
import subprocess
import logging
from typing import Optional, List, Dict


class SparkSubmitOperator(BaseOperator):
    """
    Opérateur personnalisé pour exécuter spark-submit sur le container Spark
    via docker exec. Plus propre et réutilisable que BashOperator.
    """

    @apply_defaults
    def __init__(
        self,
        script_path: str,                    # Chemin du script à l'intérieur du container Spark
        task_id: str,
        application_args: Optional[List[str]] = None,
        spark_master: str = "spark://spark:7077",
        packages: Optional[List[str]] = None,
        executor_memory: str = "2g",
        driver_memory: str = "1g",
        deploy_mode: str = "client",
        **kwargs
    ):
        super().__init__(task_id=task_id, **kwargs)
        
        self.script_path = script_path
        self.spark_master = spark_master
        self.packages = packages or []
        self.executor_memory = executor_memory
        self.driver_memory = driver_memory
        self.deploy_mode = deploy_mode
        self.application_args = application_args or []

    def execute(self, context):
        # Construction de la commande spark-submit
        cmd = [
            "docker", "exec", "spark",
            "spark-submit",
            "--master", self.spark_master,
            "--deploy-mode", self.deploy_mode,
            "--executor-memory", self.executor_memory,
            "--driver-memory", self.driver_memory,
        ]

        # Ajout des packages si nécessaire (ex: spark-sql-kafka)
        if self.packages:
            cmd.extend(["--packages", ",".join(self.packages)])

        # Ajout du script
        cmd.append(self.script_path)

        # Ajout des arguments optionnels au script
        if self.application_args:
            cmd.extend(self.application_args)

        self.log.info(f"Exécution Spark Submit : {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=7200  # 2 heures max
            )
            
            self.log.info("Spark job terminé avec succès")
            self.log.info(f"STDOUT:\n{result.stdout}")
            
            if result.stderr:
                self.log.warning(f"STDERR:\n{result.stderr}")
            
            return result.stdout

        except subprocess.CalledProcessError as e:
            self.log.error(f"Spark job a échoué avec le code {e.returncode}")
            self.log.error(f"STDOUT:\n{e.stdout}")
            self.log.error(f"STDERR:\n{e.stderr}")
            raise
        except subprocess.TimeoutExpired:
            self.log.error("Spark job a dépassé le timeout")
            raise
        except FileNotFoundError:
            self.log.error("Docker n'est pas accessible depuis le container Airflow")
            raise


class SparkStreamingOperator(SparkSubmitOperator):
    """
    Variante spécialisée pour les jobs de streaming (lance en background + gestion du PID).
    """
    def execute(self, context):
        # Pour le streaming, on ajoute le flag -d (detached) via docker exec -d
        cmd = [
            "docker", "exec", "-d", "spark",   # -d = detached
            "spark-submit",
            "--master", self.spark_master,
            "--deploy-mode", self.deploy_mode,
            "--executor-memory", self.executor_memory,
            "--driver-memory", self.driver_memory,
        ]

        if self.packages:
            cmd.extend(["--packages", ",".join(self.packages)])

        cmd.append(self.script_path)

        if self.application_args:
            cmd.extend(self.application_args)

        self.log.info(f"Lancement Spark Streaming en arrière-plan : {' '.join(cmd)}")

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.log.info("Spark Streaming lancé avec succès (mode detached)")
            return "Streaming started"
        except Exception as e:
            self.log.error(f"Erreur lors du lancement du streaming : {e}")
            raise