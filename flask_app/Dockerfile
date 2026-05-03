FROM openjdk:11-jre-slim

# Install Python
RUN apt-get update && apt-get install -y python3.9 python3-pip && rm -rf /var/lib/apt/lists/*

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
