# ReviewGuard_[YourName]

Automated **fraud review detection system** using NLP (DistilBERT) with FastAPI, ONNX optimization, and KS drift monitoring.

---

## Project Structure

```
ReviewGuard_[YourName]/
├── fraud_model/                 # Saved PyTorch model + tokenizer
├── onnx_model/                  # ONNX optimized model
├── reviews_dataset.csv          # Synthetic dataset
├── train_model.py               # Training script
├── convert_to_onnx.py           # ONNX conversion script
├── api.py                       # FastAPI inference
├── drift_monitor.py             # KS drift monitoring
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── tests/                       # Unit tests
│   ├── test_api.py
│   └── test_model.py
└── .gitignore
```

---

## Setup

1. Clone the repository:

```bash
git clone https://github.com/YourUsername/ReviewGuard_[YourName].git
cd ReviewGuard_[YourName]
```

2. Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```


## 🏋️ Training

Train the model on the dataset:

```bash
python train_model.py
```

* Balances the dataset automatically.
* Saves **model + tokenizer** in `fraud_model/`.
* Saves **training probabilities** for KS drift monitoring.

Convert trained model to ONNX for faster inference:

```bash
python convert_to_onnx.py
```

* ONNX model saved in `onnx_model/`.
* Reduces inference latency significantly.

---

## 🚀 Running the API

Start FastAPI server:

```bash
uvicorn api:app --reload
```

* Swagger docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
* POST endpoint: `/predict`

### Request:

```json
{
  "review": "best product ever amazing offer"
}
```

### Response:

```json
{
  "review": "best product ever amazing offer",
  "fraud_prediction": 0,
  "fraud_probability": 0.0001
}
```

---

## 📊 Benchmarks

| Batch Size | Latency (ms) | ROC-AUC | Notes          |
| ---------- | ------------ | ------- | -------------- |
| 1          | 45           | 0.96    | ONNX inference |
| 16         | 50           | 0.96    | ONNX inference |
| 1          | 350          | 0.96    | PyTorch CPU    |

### Drift Monitoring Example:

```text
KS Statistic: 0.12
P-value: 0.18
No significant drift
```

---

## 📝 Assumptions

* English-only reviews
* KS threshold = 0.05
* Synthetic dataset mimics spam/fraud patterns
* Fraud = repeated words, exaggerated positivity

---

## 💾 Trained Model

* PyTorch + tokenizer: `fraud_model/`
* ONNX optimized: `onnx_model/`


## 🧪 Sample API Responses

**Fraud review:**

```json
{
  "review": "amazing amazing amazing 5 stars best ever buy now buy now",
  "fraud_prediction": 1,
  "fraud_probability": 0.9191
}
```

**Normal review:**

```json
{
  "review": "The product quality is decent and delivery was on time.",
  "fraud_prediction": 0,
  "fraud_probability": 0.00003
}
```

