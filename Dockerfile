FROM apache/airflow:2.8.0-python3.8

# Switch to airflow user (very important!)
USER airflow

# Install the packages
RUN pip install --no-cache-dir \
    pymongo \
    apache-airflow-providers-mongo