FROM openjdk:11-jre-slim

# Install Python and procps (ps is required by PySpark startup scripts)
RUN apt-get update && apt-get install -y python3.9 python3-pip procps && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/usr/local/openjdk-11
ENV PATH=${JAVA_HOME}/bin:${PATH}

WORKDIR /app

# Set Python as default
RUN ln -s /usr/bin/python3.9 /usr/bin/python

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the Flask application
COPY . .

# Expose the Flask port
EXPOSE 5000

# Run the Flask app
CMD ["python", "app.py"]
