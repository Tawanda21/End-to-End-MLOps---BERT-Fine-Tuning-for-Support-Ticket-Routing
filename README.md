# End-to-End MLOps: BERT Fine-Tuning for Support Ticket Routing

This project is a learning-first, production-minded MLOps implementation for routing support tickets into three classes using a fine-tuned BERT-family model.

## What we are building

1. Data and training pipeline for transformer fine-tuning
2. Model registry artifact layout and reproducible model versioning
3. Inference service with FastAPI
4. Drift monitoring using Evidently + PSI threshold checks
5. Dashboard/observability integration path for Grafana
6. Containerized deployment flow targeting AWS ECS

## Learning roadmap

### Phase 1: Model training fundamentals

- Dataset contract and label schema
- Tokenization and batching
- Fine-tuning with Hugging Face Trainer
- Evaluation metrics (precision/recall/F1)

### Phase 2: Serving fundamentals

- API schema design with Pydantic
- Latency and throughput basics
- Health checks and structured logging

### Phase 3: Monitoring and retraining

- Data drift and concept drift overview
- PSI calculation and alert thresholds
- Triggering retraining workflows

### Phase 4: Deployment and operations

- Docker images and environment config
- ECS task/service concepts
- Basic SLOs and failure handling

## Project structure

```text
src/
  app/               # FastAPI inference service
  training/          # Fine-tuning pipeline
  monitor/           # Drift checks and alert logic
  common/            # Shared schemas and utilities
configs/             # YAML/JSON config files
scripts/             # Local run helpers
docker/              # Dockerfiles and container setup
artifacts/           # Local model/eval outputs (gitignored)
```

## Quickstart

### 1. Environment setup

Create and activate a Python virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

### 2. Prepare data

The project includes utilities to help with data setup:

**Option A: Generate sample data (recommended for quick start)**

```bash
# Generate sample training data
python -m scripts.generate_sample_data

# Or run the complete setup script
python setup.py
```

**Option B: Use your own dataset**

Prepare a CSV file at `data/tickets.csv` with these columns:
- `text`: support ticket body/title
- `label`: target class (e.g., `billing`, `technical`, `account`)

### 3. Train the model

```bash
python -m src.training.train
```

The trained model will be saved to `artifacts/model/`.

### 4. Run API locally

```bash
uvicorn src.app.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for interactive API documentation.

### 5. Run drift monitoring

```bash
python -m src.monitor.drift_check
```

## Troubleshooting

**Dataset file not found error:**
```
FileNotFoundError: Dataset file not found: .../data/tickets.csv
```

**Solution:** Run the data generation script:
```bash
python -m scripts.generate_sample_data
```

**Path resolution issues:**

The project uses absolute path resolution from the project root. Make sure you run commands from the project directory or use the provided setup utilities.

## Next implementation steps

- Add class imbalance handling in training (class weights or weighted sampler)
- Persist confusion matrix and per-class metrics in evaluation artifacts
- Add retraining email trigger in `src/monitor/alerts.py`
- Add ECS deployment artifacts
