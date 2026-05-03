FROM apache/spark:3.4.0

# Install python packages required by your training/serving code
USER root
RUN pip install --no-cache-dir scikit-learn pandas pymongo nltk

# Ensure working dir
WORKDIR /app

# Revert to default user if necessary (many spark images use root by default)
USER root

CMD ["/bin/bash"]
