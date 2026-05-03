# API Documentation for Frontend Developer

## Available Endpoints

### 1. **GET /api/sentiments** (Main dashboard)
Returns sentiment distribution + latest 50 reviews

**Response:**
```json
{
  "distribution": {
    "total": 1500,
    "positifs": 900,
    "neutres": 300,
    "negatifs": 300,
    "pourcentages": {
      "positifs": 60.0,
      "neutres": 20.0,
      "negatifs": 20.0
    }
  },
  "recent_reviews": [
    {
      "text": "Great product!",
      "score": 4.5,
      "prediction": 2.0,
      "sentiment": "Positif",
      "emoji": "😊",
      "summary": "...",
      "product_id": "B001E4KFG0"
    }
  ]
}
```
✅ **Use case:** Pie chart + list of recent reviews

---

### 2. **GET /api/stats** (Global statistics)
Returns aggregated sentiment counts

**Response:**
```json
{
  "total": 1500,
  "positifs": 900,
  "neutres": 300,
  "negatifs": 300,
  "streaming": 1500
}
```
✅ **Use case:** Dashboard cards (total count, sentiment breakdown)

---

### 3. **GET /api/live** (Real-time streaming)
Returns latest 20 streaming predictions

**Response:**
```json
[
  {
    "text": "Amazing quality",
    "score": 5.0,
    "prediction": 2.0,
    "sentiment": "Positif",
    "emoji": "😊",
    "summary": "Product quality is excellent",
    "product_id": "B001E4KFG0"
  }
]
```
✅ **Use case:** Real-time prediction feed

---

### 4. **GET /api/offline** (Batch predictions)
Returns up to 100 offline predictions

**Response:** Same format as `/api/live`

✅ **Use case:** Historical prediction table

---

## Additional Endpoints Needed for Graphs

### For Stacked Bar Chart (Predictions by Date)
Add this endpoint (to be implemented):
```
GET /api/predictions-by-date
```
**Response format:**
```json
{
  "predictions_by_date": [
    {
      "date": "2026-04-28",
      "negative": 10,
      "neutral": 25,
      "positive": 90
    },
    {
      "date": "2026-04-29",
      "negative": 15,
      "neutral": 30,
      "positive": 100
    }
  ]
}
```

---

### For Pie Chart (Product Scoring)
Add this endpoint (to be implemented):
```
GET /api/product-scoring/<product_id>
```
**Example:** `GET /api/product-scoring/B001E4KFG0`

**Response format:**
```json
{
  "product_id": "B001E4KFG0",
  "total": 250,
  "positive": 160,
  "neutral": 60,
  "negative": 30,
  "average_score": 4.2
}
```

---

## Frontend Implementation Tips

### Pie Chart (Sentiment Distribution)
```javascript
// From /api/sentiments response
const data = {
  labels: ['Positif', 'Neutre', 'Négatif'],
  datasets: [{
    data: [60.0, 20.0, 20.0],
    backgroundColor: ['#32CD32', '#FFD700', '#FF6B6B']
  }]
};
```

### Stacked Bar Chart (Predictions by Date)
```javascript
// From /api/predictions-by-date response
const dates = data.map(d => d.date);
const positive = data.map(d => d.positive);
const neutral = data.map(d => d.neutral);
const negative = data.map(d => d.negative);
```

---

## Base URL
- **Local:** `http://localhost:5000`
- **Docker:** `http://flask_app:5000` (from other containers)

## CORS
✅ CORS is enabled - can call from any origin

## No authentication required
All endpoints are public

---

## Required Collections in MongoDB
- `streaming_predictions` - main data collection with fields:
  - `text` (string)
  - `score` (float)
  - `prediction` (0.0 = negative, 1.0 = neutral, 2.0 = positive)
  - `summary` (string)
  - `product_id` (string)
  - `timestamp` (date) - needed for date grouping
