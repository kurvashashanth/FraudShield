# FraudShield 🛡️

A machine learning-based financial fraud detection system using classification, anomaly detection, and model explainability (SHAP).

## Features

- **Multi-Model Ensemble**: XGBoost, LightGBM, Random Forest, Isolation Forest
- **Real-time Scoring**: Sub-millisecond fraud probability predictions
- **Explainable AI**: SHAP-based feature importance for every prediction
- **Risk Levels**: LOW, MEDIUM, HIGH, CRITICAL classification
- **Alert Management**: Automated alert creation and resolution workflow
- **Model Monitoring**: Drift detection, performance tracking, automated retraining
- **Prometheus Metrics**: Built-in monitoring and alerting
- **Batch Processing**: High-throughput batch prediction support

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│ Transactions│────▶│  Feature    │────▶│   Models    │
│  (API/CSV)  │     │ Engineering │     │ (XGB/LGBM/  │
└─────────────┘     └─────────────┘     │  RF/ISO)    │
                                         └─────────────┘
                                                  │
                       ┌─────────────┐            │
                       │  Alerting   │◀───────────┤
                       │  & Cases    │            ▼
                       └─────────────┘     ┌─────────────┐
                                            │  SHAP       │
                                            │ Explainable │
                                            └─────────────┘
```

## Installation

```bash
git clone https://github.com/kurvashashanth/FraudShield.git
cd FraudShield

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env with your database URL
```

## Configuration

Create `.env` file:

```env
DATABASE_URL=sqlite:///fraudshield.db
# Or PostgreSQL:
# DATABASE_URL=postgresql://user:pass@localhost/fraudshield
REDIS_URL=redis://localhost:6379
```

## Usage

### Start the Server

```bash
python main.py
```

Server runs at `http://localhost:8004`

API Documentation: `http://localhost:8004/docs`

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| GET | `/metrics` | Prometheus metrics |
| POST | `/api/predict` | Single transaction scoring |
| POST | `/api/predict/batch` | Batch scoring |
| GET | `/api/transactions/{id}` | Transaction details |
| GET | `/api/transactions/account/{id}` | Account transaction history |
| GET | `/api/alerts` | List alerts |
| POST | `/api/alerts/resolve` | Resolve alert |
| POST | `/api/model/train` | Trigger retraining |
| GET | `/api/model/info` | Model information |
| GET | `/api/model/explain/{id}` | SHAP explanation |
| GET | `/api/dashboard/summary` | Dashboard metrics |
| POST | `/api/data/upload` | Upload CSV data |

### Example: Score a Transaction

```bash
curl -X POST http://localhost:8004/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn_12345678",
    "account_id": "acc_00123",
    "amount": 2500.00,
    "currency": "USD",
    "type": "purchase",
    "merchant_category": "online",
    "merchant_name": "electronics_store",
    "location": "NYC",
    "ip_address": "192.168.1.100",
    "device_id": "dev_456",
    "timestamp": "2024-01-15T14:30:00"
  }'
```

Response:
```json
{
  "transaction_id": "txn_12345678",
  "fraud_probability": 0.87,
  "is_fraud": true,
  "predicted_fraud_type": "card_not_present",
  "risk_level": "critical",
  "risk_score": 87.0,
  "top_risk_factors": [
    {"feature": "amount_zscore", "importance": 0.34},
    {"feature": "new_merchant", "importance": 0.28},
    {"feature": "velocity_1h", "importance": 0.19},
    {"feature": "new_location", "importance": 0.12},
    {"feature": "amount_deviation", "importance": 0.07}
  ],
  "model_version": "v20240115_143000",
  "timestamp": "2024-01-15T14:30:05.123456"
}
```

### Example: Batch Scoring

```bash
curl -X POST http://localhost:8004/api/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {"transaction_id": "txn_1", "account_id": "acc_1", "amount": 100, "type": "purchase", ...},
      {"transaction_id": "txn_2", "account_id": "acc_2", "amount": 5000, "type": "withdrawal", ...}
    ]
  }'
```

### Example: Get SHAP Explanation

```bash
curl http://localhost:8004/api/model/explain/txn_12345678
```

### Example: Resolve Alert

```bash
curl -X POST http://localhost:8004/api/alerts/resolve \
  -H "Content-Type: application/json" \
  -d '{
    "alert_id": 1,
    "status": "resolved",
    "resolved_by": "analyst_john",
    "notes": "Confirmed fraud - card compromised"
  }'
```

### Example: Upload Training Data

```bash
curl -X POST http://localhost:8004/api/data/upload \
  -F "file=@transactions.csv"
```

CSV Format:
```csv
transaction_id,account_id,amount,type,merchant_category,merchant_name,location,ip_address,device_id,timestamp,is_fraud
txn_001,acc_001,125.50,purchase,grocery,store_a,NYC,192.168.1.1,dev_001,2024-01-01 10:00:00,false
txn_002,acc_002,5000.00,withdrawal,,,,192.168.1.2,dev_002,2024-01-01 11:00:00,true
```

### Example: Retrain Model

```bash
curl -X POST http://localhost:8004/api/model/train \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "xgboost",
    "days_back": 90,
    "test_size": 0.2
  }'
```

### Dashboard Summary

```bash
curl http://localhost:8004/api/dashboard/summary
```

Response:
```json
{
  "total_transactions": 125000,
  "fraud_detected": 1247,
  "fraud_rate": 0.997,
  "open_alerts": 23,
  "critical_alerts": 5,
  "average_risk_score": 12.4,
  "model_version": "v20240115_143000",
  "model_auc": 0.96
}
```

## Feature Engineering

The system automatically creates 15+ features:

| Feature | Description |
|---------|-------------|
| `amount` | Transaction amount |
| `hour` | Hour of day (0-23) |
| `day_of_week` | Day of week (0-6) |
| `is_weekend` | Weekend flag |
| `merchant_category_encoded` | Encoded merchant category |
| `location_risk` | Location risk score |
| `device_risk` | Device risk score |
| `ip_risk` | IP address risk score |
| `amount_zscore` | Amount z-score per account |
| `velocity_1h` | Transaction count in last hour |
| `velocity_24h` | Transaction count in last 24h |
| `amount_deviation` | Deviation from rolling average |
| `new_merchant` | New merchant flag |
| `new_location` | New location flag |
| `new_device` | New device flag |

## Model Performance (Synthetic Data)

| Model | ROC-AUC | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| XGBoost | 0.96 | 0.89 | 0.91 | 0.90 |
| LightGBM | 0.95 | 0.87 | 0.90 | 0.88 |
| Random Forest | 0.93 | 0.85 | 0.88 | 0.86 |
| Isolation Forest | 0.88 | 0.75 | 0.82 | 0.78 |

## Explainability

SHAP (SHapley Additive exPlanations) provides:
- **Global Feature Importance**: Overall model drivers
- **Local Explanations**: Per-transaction risk factors
- **Dependence Plots**: Feature interactions
- **Force Plots**: Visual explanation of predictions

## Project Structure

```
FraudShield/
├── main.py              # FastAPI application
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
├── models/              # Trained model artifacts
├── fraudshield.db       # SQLite database
└── README.md
```

## Deployment

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "main.py"]
```

```bash
docker build -t fraudshield .
docker run -p 8004:8004 --env-file .env fraudshield
```

### Kubernetes with Monitoring

```yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: fraudshield
spec:
  selector:
    matchLabels:
      app: fraudshield
  endpoints:
  - port: metrics
    path: /metrics
```

## Monitoring

Prometheus metrics at `/metrics`:

- `fraudshield_predictions_total` - Predictions by result
- `fraudshield_prediction_latency_seconds` - Latency histogram
- `fraudshield_model_auc` - Current model AUC
- `fraudshield_active_alerts` - Open alerts count
- `fraudshield_model_drift` - Drift detection score

## Alerting Rules (Prometheus)

```yaml
groups:
- name: fraudshield
  rules:
  - alert: HighFraudRate
    expr: rate(fraudshield_predictions_total{result="fraud"}[5m]) > 0.1
    for: 5m
    labels:
      severity: critical
  - alert: ModelPerformanceDegraded
    expr: fraudshield_model_auc < 0.85
    for: 10m
    labels:
      severity: warning
  - alert: HighAlertBacklog
    expr: fraudshield_active_alerts > 100
    for: 15m
    labels:
      severity: warning
```

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new features
4. Run linting: `black . && isort . && flake8 .`
5. Submit PR

## License

MIT License

## Author

**Kurva Shashanth** - [GitHub](https://github.com/kurvashashanth)

---

*FraudShield: Protecting every transaction with intelligence.*