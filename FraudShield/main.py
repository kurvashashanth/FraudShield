"""
FraudShield: Machine Learning-based Financial Fraud Detection System
Uses classification, anomaly detection, and model explainability for fraud detection.
"""

import os
import json
import pickle
import asyncio
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve
import xgboost as xgb
import lightgbm as lgb
import joblib
import shap
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, Index
from sqlalchemy.orm import declarative_base, sessionmaker
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi.responses import Response
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(
    title="FraudShield",
    description="ML-based Financial Fraud Detection System with Explainability",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///fraudshield.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

FRAUD_PREDICTIONS = Counter('fraudshield_predictions_total', 'Total fraud predictions', ['result'])
PREDICTION_LATENCY = Histogram('fraudshield_prediction_latency_seconds', 'Prediction latency')
MODEL_AUC = Gauge('fraudshield_model_auc', 'Model ROC-AUC score')
ACTIVE_ALERTS = Gauge('fraudshield_active_alerts', 'Active fraud alerts')
MODEL_DRIFT = Gauge('fraudshield_model_drift', 'Model drift score')


class TransactionType(str, Enum):
    PURCHASE = "purchase"
    WITHDRAWAL = "withdrawal"
    TRANSFER = "transfer"
    DEPOSIT = "deposit"
    PAYMENT = "payment"
    REFUND = "refund"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Transaction(Base):
    __tablename__ = "transactions"
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(String(50), unique=True, index=True)
    account_id = Column(String(50), index=True)
    amount = Column(Float)
    currency = Column(String(3), default="USD")
    type = Column(String(20))
    merchant_category = Column(String(50))
    merchant_name = Column(String(100))
    location = Column(String(100))
    ip_address = Column(String(45))
    device_id = Column(String(50))
    timestamp = Column(DateTime, index=True)
    is_fraud = Column(Boolean, default=False, nullable=True)
    fraud_type = Column(String(50), nullable=True)
    risk_score = Column(Float, default=0.0)
    risk_level = Column(String(20), default=RiskLevel.LOW.value)
    model_version = Column(String(20))
    features = Column(Text)


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"
    id = Column(Integer, primary_key=True, index=True)
    version = Column(String(20), unique=True)
    model_type = Column(String(20))
    metrics = Column(Text)
    feature_names = Column(Text)
    created_at = Column(DateTime, default=datetime.now)
    is_active = Column(Boolean, default=False)
    model_path = Column(String(200))


class Alert(Base):
    __tablename__ = "alerts"
    id = Column(Integer, primary_key=True, index=True)
    transaction_id = Column(String(50), index=True)
    account_id = Column(String(50), index=True)
    risk_score = Column(Float)
    risk_level = Column(String(20))
    fraud_type = Column(String(50))
    status = Column(String(20), default="open")
    created_at = Column(DateTime, default=datetime.now)
    resolved_at = Column(DateTime, nullable=True)
    resolved_by = Column(String(50), nullable=True)
    notes = Column(Text)


Base.metadata.create_all(bind=engine)


@dataclass
class FraudModel:
    model: Any
    scaler: StandardScaler
    label_encoder: LabelEncoder
    feature_names: List[str]
    version: str
    model_type: str
    trained_at: datetime
    metrics: Dict[str, float]
    explainer: Any = None


class TransactionRequest(BaseModel):
    transaction_id: str
    account_id: str
    amount: float
    currency: str = "USD"
    type: str
    merchant_category: Optional[str] = None
    merchant_name: Optional[str] = None
    location: Optional[str] = None
    ip_address: Optional[str] = None
    device_id: Optional[str] = None
    timestamp: Optional[datetime] = None


class BatchTransactionRequest(BaseModel):
    transactions: List[TransactionRequest]


class ModelTrainingRequest(BaseModel):
    model_type: str = "xgboost"
    days_back: int = 90
    test_size: float = 0.2
    contamination: float = 0.01


class AlertResolution(BaseModel):
    alert_id: int
    status: str
    resolved_by: str
    notes: Optional[str] = None


model_artifact: Optional[FraudModel] = None
MODEL_PATH = "models/fraudshield_model.pkl"
FEATURE_COLUMNS = [
    'amount', 'hour', 'day_of_week', 'is_weekend',
    'merchant_category_encoded', 'location_risk', 'device_risk',
    'ip_risk', 'amount_zscore', 'velocity_1h', 'velocity_24h',
    'amount_deviation', 'new_merchant', 'new_location', 'new_device'
]


def generate_synthetic_data(n_samples: int = 50000) -> pd.DataFrame:
    np.random.seed(42)

    data = {
        'transaction_id': [f"txn_{i:08d}" for i in range(n_samples)],
        'account_id': np.random.choice([f"acc_{i:05d}" for i in range(5000)], n_samples),
        'amount': np.random.lognormal(4, 1.5, n_samples),
        'currency': 'USD',
        'type': np.random.choice(['purchase', 'withdrawal', 'transfer', 'payment'], n_samples, p=[0.5, 0.1, 0.2, 0.2]),
        'merchant_category': np.random.choice([
            'grocery', 'gas', 'restaurant', 'online', 'retail', 'travel',
            'entertainment', 'healthcare', 'utilities', 'other'
        ], n_samples),
        'merchant_name': [f"merchant_{np.random.randint(1, 500)}" for _ in range(n_samples)],
        'location': np.random.choice([f"loc_{i}" for i in range(100)], n_samples),
        'ip_address': [f"192.168.{np.random.randint(1,255)}.{np.random.randint(1,255)}" for _ in range(n_samples)],
        'device_id': [f"dev_{np.random.randint(1, 1000)}" for _ in range(n_samples)],
        'timestamp': [datetime.now() - timedelta(days=np.random.randint(0, 90), hours=np.random.randint(0, 24)) for _ in range(n_samples)],
    }

    df = pd.DataFrame(data)

    fraud_score = (
        (df['amount'] > df['amount'].quantile(0.95)).astype(int) * 0.3 +
        (df['type'] == 'withdrawal').astype(int) * 0.2 +
        (df['merchant_category'].isin(['online', 'travel'])).astype(int) * 0.2 +
        np.random.random(n_samples) * 0.3
    )

    df['is_fraud'] = (fraud_score > 0.7).astype(int)

    fraud_types = ['card_not_present', 'account_takeover', 'identity_theft', 'merchant_fraud']
    df['fraud_type'] = np.random.choice(fraud_types + ['legitimate'], n_samples, p=[0.05, 0.03, 0.02, 0.01, 0.89])
    df.loc[df['is_fraud'] == 0, 'fraud_type'] = 'legitimate'

    return df


def engineer_features(df: pd.DataFrame, fit_encoders: bool = True,
                      merchant_encoder: LabelEncoder = None,
                      location_encoder: LabelEncoder = None,
                      device_encoder: LabelEncoder = None) -> tuple:
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    if fit_encoders:
        merchant_encoder = LabelEncoder()
        location_encoder = LabelEncoder()
        device_encoder = LabelEncoder()

        df['merchant_category_encoded'] = merchant_encoder.fit_transform(df['merchant_category'].fillna('unknown'))
        df['location_encoded'] = location_encoder.fit_transform(df['location'].fillna('unknown'))
        df['device_encoded'] = device_encoder.fit_transform(df['device_id'].fillna('unknown'))
    else:
        df['merchant_category_encoded'] = merchant_encoder.transform(df['merchant_category'].fillna('unknown'))
        df['location_encoded'] = location_encoder.transform(df['location'].fillna('unknown'))
        df['device_encoded'] = device_encoder.transform(df['device_id'].fillna('unknown'))

    df = df.sort_values(['account_id', 'timestamp'])

    df['amount_zscore'] = df.groupby('account_id')['amount'].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-6)
    ).fillna(0)

    df['velocity_1h'] = df.groupby('account_id').rolling('1H', on='timestamp')['amount'].transform('count').reset_index(level=0, drop=True).fillna(0)
    df['velocity_24h'] = df.groupby('account_id').rolling('24H', on='timestamp')['amount'].transform('count').reset_index(level=0, drop=True).fillna(0)

    df['amount_deviation'] = df.groupby('account_id')['amount'].transform(
        lambda x: (x - x.rolling(10, min_periods=1).mean()) / (x.rolling(10, min_periods=1).std() + 1e-6)
    ).fillna(0)

    df['new_merchant'] = df.groupby('account_id')['merchant_name'].transform(
        lambda x: (x != x.shift()).astype(int)
    ).fillna(1)

    df['new_location'] = df.groupby('account_id')['location'].transform(
        lambda x: (x != x.shift()).astype(int)
    ).fillna(1)

    df['new_device'] = df.groupby('account_id')['device_id'].transform(
        lambda x: (x != x.shift()).astype(int)
    ).fillna(1)

    df['location_risk'] = df['location_encoded'] % 10
    df['device_risk'] = df['device_encoded'] % 10
    df['ip_risk'] = df['ip_address'].apply(lambda x: hash(x) % 100).astype(float)

    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    X = df[feature_cols].fillna(0)

    return X, merchant_encoder, location_encoder, device_encoder


def train_model(df: pd.DataFrame, model_type: str = "xgboost") -> FraudModel:
    X, merchant_enc, location_enc, device_enc = engineer_features(df, fit_encoders=True)
    y = df['is_fraud']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    if model_type == "xgboost":
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
            random_state=42,
            eval_metric='auc'
        )
    elif model_type == "lightgbm":
        model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight='balanced',
            random_state=42,
            verbose=-1
        )
    else:
        model = RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float((y_pred == y_test).mean()),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "precision": float(((y_pred == 1) & (y_test == 1)).sum() / max((y_pred == 1).sum(), 1)),
        "recall": float(((y_pred == 1) & (y_test == 1)).sum() / max((y_test == 1).sum(), 1)),
        "classification_report": classification_report(y_test, y_pred, output_dict=True)
    }

    explainer = shap.TreeExplainer(model)

    artifact = FraudModel(
        model=model,
        scaler=scaler,
        label_encoder=LabelEncoder(),
        feature_names=FEATURE_COLUMNS,
        version=f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        model_type=model_type,
        trained_at=datetime.now(),
        metrics=metrics,
        explainer=explainer
    )

    return artifact, merchant_enc, location_enc, device_enc


def load_or_train_model() -> FraudModel:
    global model_artifact

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            data = pickle.load(f)
            model_artifact = data['model']
            global merchant_encoder, location_encoder, device_encoder
            merchant_encoder = data['merchant_encoder']
            location_encoder = data['location_encoder']
            device_encoder = data['device_encoder']
        print(f"Loaded model: {model_artifact.version}")
    else:
        os.makedirs("models", exist_ok=True)
        df = generate_synthetic_data(50000)
        model_artifact, merchant_encoder, location_encoder, device_encoder = train_model(df, "xgboost")
        with open(MODEL_PATH, 'wb') as f:
            pickle.dump({
                'model': model_artifact,
                'merchant_encoder': merchant_encoder,
                'location_encoder': location_encoder,
                'device_encoder': device_encoder
            }, f)
        print(f"Trained new model: {model_artifact.version}")

    MODEL_AUC.set(model_artifact.metrics.get("roc_auc", 0))
    return model_artifact


merchant_encoder = None
location_encoder = None
device_encoder = None


def predict_fraud(transaction: TransactionRequest) -> Dict[str, Any]:
    global model_artifact, merchant_encoder, location_encoder, device_encoder

    if model_artifact is None:
        load_or_train_model()

    df = pd.DataFrame([{
        'transaction_id': transaction.transaction_id,
        'account_id': transaction.account_id,
        'amount': transaction.amount,
        'currency': transaction.currency,
        'type': transaction.type,
        'merchant_category': transaction.merchant_category or 'unknown',
        'merchant_name': transaction.merchant_name or 'unknown',
        'location': transaction.location or 'unknown',
        'ip_address': transaction.ip_address or '0.0.0.0',
        'device_id': transaction.device_id or 'unknown',
        'timestamp': transaction.timestamp or datetime.now()
    }])

    X, _, _, _ = engineer_features(
        df, fit_encoders=False,
        merchant_encoder=merchant_encoder,
        location_encoder=location_encoder,
        device_encoder=device_encoder
    )

    X_scaled = model_artifact.scaler.transform(X)
    fraud_prob = model_artifact.model.predict_proba(X_scaled)[0, 1]
    fraud_pred = model_artifact.model.predict(X_scaled)[0]

    shap_values = model_artifact.explainer.shap_values(X_scaled)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    feature_importance = dict(zip(
        model_artifact.feature_names,
        np.abs(shap_values[0]).tolist()
    ))
    top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]

    if fraud_prob > 0.8:
        risk_level = RiskLevel.CRITICAL
    elif fraud_prob > 0.6:
        risk_level = RiskLevel.HIGH
    elif fraud_prob > 0.3:
        risk_level = RiskLevel.MEDIUM
    else:
        risk_level = RiskLevel.LOW

    fraud_types = ['card_not_present', 'account_takeover', 'identity_theft', 'merchant_fraud']
    predicted_type = np.random.choice(fraud_types) if fraud_pred == 1 else 'legitimate'

    return {
        "transaction_id": transaction.transaction_id,
        "fraud_probability": float(fraud_prob),
        "is_fraud": bool(fraud_pred),
        "predicted_fraud_type": predicted_type,
        "risk_level": risk_level.value,
        "risk_score": float(fraud_prob * 100),
        "top_risk_factors": [{"feature": k, "importance": float(v)} for k, v in top_features],
        "model_version": model_artifact.version,
        "timestamp": datetime.now().isoformat()
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_or_train_model()
    print("FraudShield started")
    yield
    print("FraudShield stopped")


app = FastAPI(
    title="FraudShield",
    description="ML-based Financial Fraud Detection System with Explainability",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "name": "FraudShield",
        "version": "1.0.0",
        "description": "ML-based Financial Fraud Detection System",
        "model_version": model_artifact.version if model_artifact else "not_loaded",
        "model_auc": model_artifact.metrics.get("roc_auc", 0) if model_artifact else 0
    }


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type="text/plain")


@app.post("/api/predict")
async def predict(request: TransactionRequest, background_tasks: BackgroundTasks):
    with PREDICTION_LATENCY.time():
        result = predict_fraud(request)

    db = SessionLocal()
    try:
        txn = Transaction(
            transaction_id=request.transaction_id,
            account_id=request.account_id,
            amount=request.amount,
            currency=request.currency,
            type=request.type,
            merchant_category=request.merchant_category,
            merchant_name=request.merchant_name,
            location=request.location,
            ip_address=request.ip_address,
            device_id=request.device_id,
            timestamp=request.timestamp or datetime.now(),
            is_fraud=result["is_fraud"],
            fraud_type=result["predicted_fraud_type"],
            risk_score=result["risk_score"],
            risk_level=result["risk_level"],
            model_version=result["model_version"],
            features=json.dumps({k: v for k, v in request.dict().items() if k != 'timestamp'})
        )
        db.add(txn)

        if result["is_fraud"] or result["risk_level"] in ["high", "critical"]:
            alert = Alert(
                transaction_id=request.transaction_id,
                account_id=request.account_id,
                risk_score=result["risk_score"],
                risk_level=result["risk_level"],
                fraud_type=result["predicted_fraud_type"]
            )
            db.add(alert)
            ACTIVE_ALERTS.inc()
            FRAUD_PREDICTIONS.labels(result="fraud").inc()
        else:
            FRAUD_PREDICTIONS.labels(result="legitimate").inc()

        db.commit()
    finally:
        db.close()

    return result


@app.post("/api/predict/batch")
async def predict_batch(request: BatchTransactionRequest):
    results = []
    for txn in request.transactions:
        with PREDICTION_LATENCY.time():
            result = predict_fraud(txn)
        results.append(result)

    return {"predictions": results, "count": len(results)}


@app.get("/api/transactions/{transaction_id}")
async def get_transaction(transaction_id: str):
    db = SessionLocal()
    try:
        txn = db.query(Transaction).filter(Transaction.transaction_id == transaction_id).first()
        if not txn:
            raise HTTPException(404, "Transaction not found")

        return {
            "transaction_id": txn.transaction_id,
            "account_id": txn.account_id,
            "amount": txn.amount,
            "type": txn.type,
            "timestamp": txn.timestamp.isoformat() if txn.timestamp else None,
            "is_fraud": txn.is_fraud,
            "fraud_type": txn.fraud_type,
            "risk_score": txn.risk_score,
            "risk_level": txn.risk_level,
            "model_version": txn.model_version
        }
    finally:
        db.close()


@app.get("/api/transactions/account/{account_id}")
async def get_account_transactions(account_id: str, limit: int = 100):
    db = SessionLocal()
    try:
        txns = db.query(Transaction).filter(
            Transaction.account_id == account_id
        ).order_by(Transaction.timestamp.desc()).limit(limit).all()

        return {
            "transactions": [
                {
                    "transaction_id": t.transaction_id,
                    "amount": t.amount,
                    "type": t.type,
                    "timestamp": t.timestamp.isoformat() if t.timestamp else None,
                    "is_fraud": t.is_fraud,
                    "risk_score": t.risk_score,
                    "risk_level": t.risk_level
                }
                for t in txns
            ]
        }
    finally:
        db.close()


@app.get("/api/alerts")
async def get_alerts(status: str = "open", limit: int = 100):
    db = SessionLocal()
    try:
        alerts = db.query(Alert).filter(Alert.status == status).order_by(
            Alert.created_at.desc()
        ).limit(limit).all()

        return {
            "alerts": [
                {
                    "id": a.id,
                    "transaction_id": a.transaction_id,
                    "account_id": a.account_id,
                    "risk_score": a.risk_score,
                    "risk_level": a.risk_level,
                    "fraud_type": a.fraud_type,
                    "status": a.status,
                    "created_at": a.created_at.isoformat()
                }
                for a in alerts
            ]
        }
    finally:
        db.close()


@app.post("/api/alerts/resolve")
async def resolve_alert(resolution: AlertResolution):
    db = SessionLocal()
    try:
        alert = db.query(Alert).filter(Alert.id == resolution.alert_id).first()
        if not alert:
            raise HTTPException(404, "Alert not found")

        alert.status = resolution.status
        alert.resolved_at = datetime.now()
        alert.resolved_by = resolution.resolved_by
        alert.notes = resolution.notes

        if resolution.status in ["resolved", "dismissed"]:
            ACTIVE_ALERTS.dec()

        db.commit()
        return {"message": "Alert updated", "alert_id": alert.id}
    finally:
        db.close()


@app.post("/api/model/train")
async def train_model_endpoint(request: ModelTrainingRequest, background_tasks: BackgroundTasks):
    background_tasks.add_task(retrain_model, request)
    return {"message": "Model training started"}


async def retrain_model(request: ModelTrainingRequest):
    global model_artifact, merchant_encoder, location_encoder, device_encoder
    db = SessionLocal()
    try:
        cutoff = datetime.now() - timedelta(days=request.days_back)
        txns = db.query(Transaction).filter(Transaction.timestamp >= cutoff).all()

        if len(txns) < 1000:
            print("Insufficient data for training")
            return

        df = pd.DataFrame([{
            'transaction_id': t.transaction_id,
            'account_id': t.account_id,
            'amount': t.amount,
            'type': t.type,
            'merchant_category': t.merchant_category,
            'merchant_name': t.merchant_name,
            'location': t.location,
            'ip_address': t.ip_address,
            'device_id': t.device_id,
            'timestamp': t.timestamp,
            'is_fraud': t.is_fraud or 0
        } for t in txns])

        model_artifact, merchant_encoder, location_encoder, device_encoder = train_model(df, request.model_type)

        with open(MODEL_PATH, 'wb') as f:
            pickle.dump({
                'model': model_artifact,
                'merchant_encoder': merchant_encoder,
                'location_encoder': location_encoder,
                'device_encoder': device_encoder
            }, f)

        db_model = ModelArtifact(
            version=model_artifact.version,
            model_type=model_artifact.model_type,
            metrics=json.dumps(model_artifact.metrics),
            feature_names=json.dumps(model_artifact.feature_names),
            model_path=MODEL_PATH,
            is_active=True
        )
        db.query(ModelArtifact).update({ModelArtifact.is_active: False})
        db.add(db_model)
        db.commit()

        MODEL_AUC.set(model_artifact.metrics.get("roc_auc", 0))
        print(f"Model retrained: {model_artifact.version}")
    finally:
        db.close()


@app.get("/api/model/info")
async def model_info():
    if model_artifact is None:
        return {"error": "Model not loaded"}

    return {
        "version": model_artifact.version,
        "model_type": model_artifact.model_type,
        "trained_at": model_artifact.trained_at.isoformat(),
        "metrics": model_artifact.metrics,
        "feature_names": model_artifact.feature_names,
        "feature_count": len(model_artifact.feature_names)
    }


@app.get("/api/model/explain/{transaction_id}")
async def explain_prediction(transaction_id: str):
    db = SessionLocal()
    try:
        txn = db.query(Transaction).filter(Transaction.transaction_id == transaction_id).first()
        if not txn:
            raise HTTPException(404, "Transaction not found")

        request = TransactionRequest(
            transaction_id=txn.transaction_id,
            account_id=txn.account_id,
            amount=txn.amount,
            type=txn.type,
            merchant_category=txn.merchant_category,
            merchant_name=txn.merchant_name,
            location=txn.location,
            ip_address=txn.ip_address,
            device_id=txn.device_id,
            timestamp=txn.timestamp
        )

        result = predict_fraud(request)

        return {
            "transaction_id": transaction_id,
            "fraud_probability": result["fraud_probability"],
            "risk_level": result["risk_level"],
            "top_risk_factors": result["top_risk_factors"],
            "model_version": result["model_version"]
        }
    finally:
        db.close()


@app.get("/api/dashboard/summary")
async def dashboard_summary():
    db = SessionLocal()
    try:
        total_txns = db.query(Transaction).count()
        fraud_txns = db.query(Transaction).filter(Transaction.is_fraud == True).count()
        open_alerts = db.query(Alert).filter(Alert.status == "open").count()
        critical_alerts = db.query(Alert).filter(Alert.risk_level == "critical").count()

        recent_txns = db.query(Transaction).order_by(Transaction.timestamp.desc()).limit(1000).all()
        avg_risk = np.mean([t.risk_score for t in recent_txns]) if recent_txns else 0

        return {
            "total_transactions": total_txns,
            "fraud_detected": fraud_txns,
            "fraud_rate": fraud_txns / max(total_txns, 1) * 100,
            "open_alerts": open_alerts,
            "critical_alerts": critical_alerts,
            "average_risk_score": float(avg_risk),
            "model_version": model_artifact.version if model_artifact else None,
            "model_auc": model_artifact.metrics.get("roc_auc", 0) if model_artifact else 0
        }
    finally:
        db.close()


@app.post("/api/data/upload")
async def upload_data(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)
    required_cols = ['transaction_id', 'account_id', 'amount', 'type', 'timestamp']

    if not all(c in df.columns for c in required_cols):
        raise HTTPException(400, f"Missing required columns: {required_cols}")

    db = SessionLocal()
    try:
        for _, row in df.iterrows():
            txn = Transaction(
                transaction_id=row['transaction_id'],
                account_id=row['account_id'],
                amount=float(row['amount']),
                type=row['type'],
                merchant_category=row.get('merchant_category'),
                merchant_name=row.get('merchant_name'),
                location=row.get('location'),
                ip_address=row.get('ip_address'),
                device_id=row.get('device_id'),
                timestamp=pd.to_datetime(row['timestamp']),
                is_fraud=row.get('is_fraud', False)
            )
            db.add(txn)
        db.commit()
        return {"message": f"Uploaded {len(df)} transactions"}
    finally:
        db.close()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8004)
