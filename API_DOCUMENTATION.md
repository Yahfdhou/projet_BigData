# API Documentation for Frontend Developer

## Available Endpoints

### 1. **GET /api/sentiments** (Main dashboard)
Returns sentiment distribution + latest 50 reviews

**Response:**
# API Documentation for Frontend Developer

## Base URL
- Local: `http://localhost:5000`
- Docker from other containers: `http://flask_app:5000`

## Authentication Model
- Authentication uses a JWT access token.
- The token is returned by `POST /api/auth/register` and `POST /api/auth/login`.
- Protected endpoints must send `Authorization: Bearer <access_token>`.
- Default token lifetime is 24 hours unless `JWT_ACCESS_TOKEN_EXPIRES_MINUTES` is changed.

## Auth Endpoints

### 1. `POST /api/auth/register`
Creates a new user and returns an access token immediately.

Request body:
```json
{
  "username": "ahmed123",
  "email": "ahmed@example.com",
  "password": "secret123",
  "full_name": "Ahmed Ali"
}
```

Frontend fetch example:
```javascript
const response = await fetch("http://localhost:5000/api/auth/register", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    username: "ahmed123",
    email: "ahmed@example.com",
    password: "secret123",
    full_name: "Ahmed Ali"
  })
});
```

Success response:
```json
{
  "status": "success",
  "message": "user registered successfully",
  "token_type": "Bearer",
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "expires_at": "2026-05-05T10:00:00+00:00",
  "user": {
    "id": "663738c7f2f3f6f8f2b8a111",
    "username": "ahmed123",
    "email": "ahmed@example.com",
    "full_name": "Ahmed Ali",
    "role": "user",
    "is_active": true,
    "created_at": "2026-05-04T10:00:00+00:00",
    "updated_at": "2026-05-04T10:00:00+00:00",
    "last_login": null
  }
}
```

Common errors:
- `400` if a required field is missing or invalid.
- `409` if username or email already exists.

### 2. `POST /api/auth/login`
Logs in with email or username and returns a fresh access token.

Request body using email:
```json
{
  "identifier": "ahmed@example.com",
  "password": "secret123"
}
```

Request body using username:
```json
{
  "identifier": "ahmed123",
  "password": "secret123"
}
```

Frontend fetch example:
```javascript
const response = await fetch("http://localhost:5000/api/auth/login", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    identifier: "ahmed@example.com",
    password: "secret123"
  })
});
```

Success response:
```json
{
  "status": "success",
  "message": "login successful",
  "token_type": "Bearer",
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "expires_at": "2026-05-05T10:00:00+00:00",
  "user": {
    "id": "663738c7f2f3f6f8f2b8a111",
    "username": "ahmed123",
    "email": "ahmed@example.com",
    "full_name": "Ahmed Ali",
    "role": "user",
    "is_active": true,
    "created_at": "2026-05-04T10:00:00+00:00",
    "updated_at": "2026-05-04T10:10:00+00:00",
    "last_login": "2026-05-04T10:10:00+00:00"
  }
}
```

Common errors:
- `400` if identifier or password is missing.
- `401` if credentials are invalid.

### 3. `GET /api/auth/me`
Returns the authenticated user based on the Bearer token.

Request header:
```http
Authorization: Bearer <access_token>
```

Frontend fetch example:
```javascript
const response = await fetch("http://localhost:5000/api/auth/me", {
  headers: {
    Authorization: `Bearer ${accessToken}`
  }
});
```

Success response:
```json
{
  "status": "success",
  "user": {
    "id": "663738c7f2f3f6f8f2b8a111",
    "username": "ahmed123",
    "email": "ahmed@example.com",
    "full_name": "Ahmed Ali",
    "role": "user",
    "is_active": true,
    "created_at": "2026-05-04T10:00:00+00:00",
    "updated_at": "2026-05-04T10:10:00+00:00",
    "last_login": "2026-05-04T10:10:00+00:00"
  }
}
```

### 4. `GET /api/users`
Returns the registered users with their public info. This endpoint is protected by JWT.

Optional query params:
- `limit` maximum number of users to return, default `100`, max `500`.

Request header:
```http
Authorization: Bearer <access_token>
```

Frontend fetch example:
```javascript
const response = await fetch("http://localhost:5000/api/users?limit=50", {
  headers: {
    Authorization: `Bearer ${accessToken}`
  }
});
```

Success response:
```json
{
  "status": "success",
  "count": 2,
  "users": [
    {
      "id": "663738c7f2f3f6f8f2b8a111",
      "username": "ahmed123",
      "email": "ahmed@example.com",
      "full_name": "Ahmed Ali",
      "role": "user",
      "is_active": true,
      "created_at": "2026-05-04T10:00:00+00:00",
      "updated_at": "2026-05-04T10:10:00+00:00",
      "last_login": "2026-05-04T10:10:00+00:00"
    }
  ]
}
```

Common errors:
- `401` if the token is missing, invalid, or expired.

## Existing Public API Endpoints
These remain public and do not require authentication.

- `GET /api/live` latest 20 streaming predictions
- `GET /api/offline` historical predictions
- `GET /api/sentiments` distribution + latest 50 reviews
- `GET /api/stats` global counts
- `GET /api/predictions-by-date` grouped by date
- `GET /api/predictions-by-month` grouped by month
- `GET /api/product-scoring/<product_id>` product summary
- `GET /api/products` list of product ids
- `POST /api/predict` and `POST /api/predict/spark` sentiment prediction

## MongoDB Collections Needed
- `users`
  - `username`
  - `username_key`
  - `email`
  - `email_key`
  - `password_hash`
  - `full_name`
  - `role`
  - `is_active`
  - `created_at`
  - `updated_at`
  - `last_login`
- `streaming_predictions`
  - `text`
  - `score`
  - `prediction`
  - `summary`
  - `product_id`

## Frontend Notes
- Store the `access_token` after register/login.
- Send it in every protected request using `Authorization: Bearer <token>`.
- If the API returns `401`, redirect the user to login and clear the stored token.
