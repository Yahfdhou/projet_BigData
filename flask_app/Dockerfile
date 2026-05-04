FROM python:3.9-slim

# Install Java 17 runtime, procps and native libraries for Spark
RUN apt-get update && apt-get install -y \
    openjdk-17-jre-headless \
    procps \
    libsnappy1v5 \
    libc6 \
    libgcc1 && \
    rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
ENV PATH=${JAVA_HOME}/bin:${PATH}

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the Flask application
COPY . .

# Expose the Flask port
EXPOSE 5000

# Run the Flask app
CMD ["python", "app.py"]
