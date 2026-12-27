# RecSys | Movie Recommendation System

RecSys showcases a team-built Spring Boot movie platform with a Python/FastAPI
recommendation backend, originally developed as LauPhim. The recommendation component uses PyTorch LightGCN,
temporal evaluation, candidate generation, reranking, and model-serving workflows.

## Start here

- [Recommendation backend](recommendation_backend/README.md): training, serving, evaluation and staging limitations.
- [Original team project and full contributor history](https://github.com/LGL-aml/MSS301-MovieRecomendSystem).
- [Source snapshot](https://github.com/LGL-aml/MSS301-MovieRecomendSystem/tree/b7c63ace86dfb88ec882a705134ea339235563cd): public upstream main at commit `b7c63ac`.
- [Original team report](https://github.com/LGL-aml/MSS301-MovieRecomendSystem/blob/b7c63ace86dfb88ec882a705134ea339235563cd/paper.pdf).
- [Separate LightGCN research benchmark](https://github.com/Naammmdz/RecSys/tree/research/lightgcn-benchmark): prior RecSys reproducible RecBole experiments. These are separate from the LauPhim application.

This repository is a sanitized snapshot of the **team project**, not a claim of
sole authorship. GitHub's original team repository retains each contributor's
history. Original project documentation follows. The copy excludes a generated
proxy log and links to the original PDF instead of duplicating it. Payment keys
must be supplied through environment variables. All example tokens, seed
accounts and credentials are for local testing only; replace before deployment.

---

Microservices movie platform with Keycloak OIDC, Spring Boot backend, and FastAPI recommendation engine.

## System Architecture

| Service | Port | Role |
|---------|------|------|
| `api-gateway` | 8080 | JWT enforcement, routing, CORS |
| `core-service` | 8081 (internal) | Catalog, profiles, admin movies, stream proxy |
| `identity-service` | 8083 | User registration lifecycle + Kafka events |
| `keycloak` | 8082 | Identity Provider (OIDC) |
| `discovery-server` | 8761 | Eureka service registry |
| `recommendation-service` | 8000 | LightGCN recommendations |

### Auth model (production)

- **Login**: Frontend → Keycloak OIDC (Auth Code + PKCE) via Auth.js
- **API calls**: Bearer JWT validated at API Gateway (JWK)
- **Register**: `POST /api/identity/register` → Keycloak Admin API + `user.registered` Kafka event
- **Admin**: Requires `ADMIN` realm role

### Infrastructure

- PostgreSQL, Redis, Kafka (KRaft), Grafana + Prometheus + Loki

---

## Quick Start (Docker)

```bash
cp .env.example .env
docker compose up -d
```

### Frontend

```bash
cd ../MSS301-MovieRecomendSystem-FE
cp .env.local.example .env.local
pnpm install && pnpm dev
```

Set `AUTH_KEYCLOAK_ISSUER=http://localhost:8082/realms/lauphim-realm` in `.env.local`.

### Test users (Keycloak realm import)

| Email | Password | Role |
|-------|----------|------|
| admin@example.invalid | demo-only-change-me-2 | ADMIN |
| user@example.invalid | demo-only-change-me-3 | USER |

---

## API Documentation

- Gateway Swagger: http://localhost:8080/swagger-ui.html
- Recommendation: http://localhost:8000/docs

---

## Example API flows

### Register (public)

```bash
curl -X POST http://localhost:8080/api/identity/register \
  -H "Content-Type: application/json" \
  -d '{"email":"new@example.com","password":"password123","fullName":"New User"}'
```

### Authenticated request

Obtain access token via Keycloak OIDC (or FE login), then:

```bash
curl http://localhost:8080/api/users/me \
  -H "Authorization: Bearer <ACCESS_TOKEN>"
```

---

## Hybrid local development

```bash
docker compose -f docker-compose.infra.yml up -d
```

Start services in order: discovery-server → identity-service → core-service → api-gateway → recommendation-service.

```bash
mvn -pl discovery-server spring-boot:run
mvn -pl identity-service spring-boot:run
mvn -pl core-service spring-boot:run
mvn -pl api-gateway spring-boot:run
```
