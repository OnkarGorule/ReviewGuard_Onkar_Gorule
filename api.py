from fastapi import FastAPI
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
from transformers import DistilBertTokenizer
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer
app = FastAPI()


# tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
# tokenizer.save_pretrained("fraud_model")
# model = DistilBertForSequenceClassification.from_pretrained("fraud_model")


tokenizer = AutoTokenizer.from_pretrained("onnx_model")
model = ORTModelForSequenceClassification.from_pretrained("onnx_model")

@app.get("/")
def home():
    return {"message":"Fraud Review Detection API"}


from fastapi import FastAPI
from pydantic import BaseModel
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import pandas as pd

# -----------------------------
# 1️⃣ FastAPI App & Request Schema
# -----------------------------
app = FastAPI()

class ReviewRequest(BaseModel):
    review: str

# -----------------------------
# 2️⃣ Load Model & Tokenizer
# -----------------------------
tokenizer = DistilBertTokenizer.from_pretrained("fraud_model")
model = DistilBertForSequenceClassification.from_pretrained("fraud_model")
model.eval()  # Important for inference

# -----------------------------
# 3️⃣ Prediction Endpoint
# -----------------------------
@app.post("/predict")
def predict_review(req: ReviewRequest):
    inputs = tokenizer(req.review, return_tensors="pt", truncation=True, padding=True, max_length=128)
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
    
    fraud_prob = float(probs[0][1])
    fraud_pred = int(torch.argmax(probs))
    
    # -----------------------------
    # Log live probabilities for drift monitoring
    # -----------------------------
    pd.DataFrame({"fraud_probability": [fraud_prob]}).to_csv(
        "live_predictions.csv", mode="a", header=False, index=False
    )
    
    # -----------------------------
    # Return response
    # -----------------------------
    return {
        "review": req.review,
        "fraud_prediction": fraud_pred,
        "fraud_probability": round(fraud_prob, 4)
    }
