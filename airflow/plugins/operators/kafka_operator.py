"""
Opérateur Airflow custom pour Kafka.
Permet de créer des topics et envoyer des messages directement depuis un DAG.
"""

from airflow.models import BaseOperator
from airflow.utils.decorators import apply_defaults
from kafka import KafkaAdminClient, KafkaProducer
from kafka.admin import NewTopic
from kafka.errors import TopicAlreadyExistsError
import json, logging

class KafkaTopicOperator(BaseOperator):
    """Crée un topic Kafka s'il n'existe pas encore."""
    
    @apply_defaults
    def __init__(
        self,
        topic_name: str,
        bootstrap_servers: str = 'kafka:29092',
        num_partitions: int = 3,
        replication_factor: int = 1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.topic_name         = topic_name
        self.bootstrap_servers  = bootstrap_servers
        self.num_partitions     = num_partitions
        self.replication_factor = replication_factor
    
    def execute(self, context):
        admin = KafkaAdminClient(bootstrap_servers=[self.bootstrap_servers])
        
        try:
            topic = NewTopic(
                name=self.topic_name,
                num_partitions=self.num_partitions,
                replication_factor=self.replication_factor
            )
            admin.create_topics([topic])
            self.log.info(f"Topic '{self.topic_name}' créé ({self.num_partitions} partitions)")
        
        except TopicAlreadyExistsError:
            self.log.info(f"Topic '{self.topic_name}' existe déjà")
        
        finally:
            admin.close()
        
        return self.topic_name


class KafkaProduceOperator(BaseOperator):
    """Envoie un message de test dans un topic Kafka."""
    
    @apply_defaults
    def __init__(
        self,
        topic_name: str,
        message: dict,
        bootstrap_servers: str = 'kafka:29092',
        **kwargs
    ):
        super().__init__(**kwargs)
        self.topic_name        = topic_name
        self.message           = message
        self.bootstrap_servers = bootstrap_servers
    
    def execute(self, context):
        producer = KafkaProducer(
            bootstrap_servers=[self.bootstrap_servers],
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        
        future = producer.send(self.topic_name, value=self.message)
        result = future.get(timeout=10)
        producer.flush()
        producer.close()
        
        self.log.info(
            f"Message envoyé → topic='{self.topic_name}' "
            f"partition={result.partition} offset={result.offset}"
        )
        return result.offset