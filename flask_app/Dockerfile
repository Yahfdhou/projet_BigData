FROM eclipse-temurin:17-jre-jammy

# Install Python and utilities needed by Flask/PySpark
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    procps \
    libsnappy1v5 \
    libc6 \
    libgcc1 && \
    rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3 /usr/bin/python

ENV JAVA_HOME=/opt/java/openjdk
ENV PATH=${JAVA_HOME}/bin:${PATH}

WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy the Flask application
COPY . .

# Expose the Flask port
EXPOSE 5000

# Run the Flask app
CMD ["python3", "app.py"]
