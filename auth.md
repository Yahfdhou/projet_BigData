# Auth API Guide

Ce document décrit l’API d’authentification disponible dans le backend Flask.

## Base URL

- Local : `http://localhost:5000`
- Docker : `http://flask_app:5000` (depuis les autres conteneurs)

## Modèle d’authentification

- L’authentification utilise un **JWT access token**.
- Le token est renvoyé par `POST /api/auth/register` et `POST /api/auth/login`.
- Pour appeler les routes protégées, il faut envoyer :

```http
Authorization: Bearer <access_token>
```

- Le token est valide pendant 24 heures par défaut.

## Endpoints

### 1. `POST /api/auth/register`

Crée un nouvel utilisateur et renvoie directement un access token.

#### Body JSON

```json
{
  "username": "ahmed123",
  "email": "ahmed@example.com",
  "password": "secret123",
  "full_name": "Ahmed Ali"
}
```

#### Exemple frontend

```javascript
const response = await fetch("http://localhost:5000/api/auth/register", {
  method: "POST",
  headers: {
    "Content-Type": "application/json"
  },
  body: JSON.stringify({
    username: "ahmed123",
    email: "ahmed@example.com",
    password: "secret123",
    full_name: "Ahmed Ali"
  })
});

const data = await response.json();
```

#### Réponse attendue en succès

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

#### Erreurs possibles

- `400` : champ manquant ou invalide.
- `409` : nom d’utilisateur ou email déjà utilisé.

---

### 2. `POST /api/auth/login`

Permet de se connecter avec `email` ou `username`.

#### Body JSON avec email

```json
{
  "identifier": "ahmed@example.com",
  "password": "secret123"
}
```

#### Body JSON avec username

```json
{
  "identifier": "ahmed123",
  "password": "secret123"
}
```

#### Exemple frontend

```javascript
const response = await fetch("http://localhost:5000/api/auth/login", {
  method: "POST",
  headers: {
    "Content-Type": "application/json"
  },
  body: JSON.stringify({
    identifier: "ahmed@example.com",
    password: "secret123"
  })
});

const data = await response.json();
```

#### Réponse attendue en succès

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

#### Erreurs possibles

- `400` : `identifier` ou `password` manquant.
- `401` : identifiants invalides.

---

### 3. `GET /api/auth/me`

Retourne l’utilisateur connecté à partir du JWT envoyé dans le header.

#### Header requis

```http
Authorization: Bearer <access_token>
```

#### Exemple frontend

```javascript
const response = await fetch("http://localhost:5000/api/auth/me", {
  headers: {
    Authorization: `Bearer ${accessToken}`
  }
});

const data = await response.json();
```

#### Réponse attendue en succès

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

#### Erreurs possibles

- `401` : token manquant.
- `401` : token invalide ou expiré.

---

### 4. `GET /api/users`

Retourne la liste des utilisateurs enregistrés avec leurs informations publiques.

#### Header requis

```http
Authorization: Bearer <access_token>
```

#### Paramètre optionnel

- `limit` : nombre maximum d’utilisateurs à retourner. Valeur par défaut `100`, maximum `500`.

#### Exemple frontend

```javascript
const response = await fetch("http://localhost:5000/api/users?limit=50", {
  headers: {
    Authorization: `Bearer ${accessToken}`
  }
});

const data = await response.json();
```

#### Réponse attendue en succès

```json
{
  "status": "success",
  "count": 1,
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

#### Erreurs possibles

- `401` : token manquant.
- `401` : token invalide ou expiré.

## Méthode de test rapide

### Avec cURL

#### Inscription

```bash
curl -X POST http://localhost:5000/api/auth/register ^
  -H "Content-Type: application/json" ^
  -d "{\"username\":\"ahmed123\",\"email\":\"ahmed@example.com\",\"password\":\"secret123\",\"full_name\":\"Ahmed Ali\"}"
```

#### Connexion

```bash
curl -X POST http://localhost:5000/api/auth/login ^
  -H "Content-Type: application/json" ^
  -d "{\"identifier\":\"ahmed@example.com\",\"password\":\"secret123\"}"
```

#### Appel protégé

```bash
curl http://localhost:5000/api/auth/me ^
  -H "Authorization: Bearer <access_token>"
```

### Ce qu’il faut vérifier

1. `register` doit renvoyer `status = success` et un `access_token`.
2. `login` doit renvoyer `status = success` et un nouveau `access_token`.
3. `me` doit renvoyer les données du bon utilisateur.
4. `users` doit renvoyer la liste des utilisateurs seulement si le token est valide.
5. En cas de token expiré, la réponse doit être `401`.

## Format du token à stocker côté frontend

Il est recommandé de stocker uniquement `access_token` dans `localStorage` ou `sessionStorage`.

Exemple :

```javascript
localStorage.setItem("access_token", data.access_token);
```

Puis réutiliser le token dans chaque requête protégée :

```javascript
headers: {
  Authorization: `Bearer ${localStorage.getItem("access_token")}`
}
```

## Règle importante pour le frontend

- Si la réponse est `401`, il faut supprimer le token local et rediriger vers la page de login.
- Les données utilisateur renvoyées n’incluent pas le mot de passe.
- Le backend renvoie toujours des réponses JSON avec un champ `status`.