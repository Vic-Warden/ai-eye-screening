# AI Eye Screening

AI-powered diabetic retinopathy tele-screening platform.
Lambda architecture (streaming, batch & real-time) on Kubernetes: Kafka, Spark, MinIO, MLflow, FastAPI & Grafana.

## The problem
Diabetic retinopathy is a leading cause of blindness in working-age adults, and access to ophthalmologists is limited.
This project simulates a network of retinal cameras (pharmacies, GPs, opticians) that stream fundus images to an AI model.
Patients get a result in seconds, and severe cases trigger an immediate alert to an ophthalmologist.

## Architecture

| Layer | Tool | Role |
|---|---|---|
| Ingestion | Kafka (Strimzi) | Receives image events from the cameras |
| Storage | MinIO | S3-compatible data lake for images |
| Speed layer | FastAPI + CNN model | Grades each image in real time |
| Batch layer | Spark + MLflow | Nightly retraining and statistics |
| Serving layer | PostgreSQL | Stores results for dashboards |
| Dataviz | Grafana | Real-time screening dashboard |
| Orchestration | Kubernetes | Portability (HDS compliance), high availability, autoscaling |

![Architecture](docs/architecture.png)

## Repository structure
```
services/   Application code, one folder per component
k8s/        Kubernetes manifests, same split as services/
grafana/    Dashboard definitions
notebooks/  Data exploration and model training
data/       Dataset instructions and demo samples
scripts/    Cluster setup and deployment
docs/       Diagrams, project plan and slides
```

## Getting started
```bash
cp .env.example .env
./scripts/setup-cluster.sh
./scripts/deploy.sh
```

## Team
- Member 1: Problem & data presentation
- Member 2: Data classification
- Member 3: KPIs & results
- Member 4: Data architecture
- Member 5: Dataviz & demo
