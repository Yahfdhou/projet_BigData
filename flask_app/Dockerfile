FROM python:3.9-slim

# Install Java runtime, procps and native libraries for Spark
RUN apt-get update && apt-get install -y \
    default-jre-headless \
    procps \
    libsnappy1v5 \
    libc6 \
    libgcc1 && \
    rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PATH=${JAVA_HOME}/bin:${PATH}
ENV JAVA_TOOL_OPTIONS="-Xmx512m -Xms256m"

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
