from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

# Load trained model
model = ORTModelForSequenceClassification.from_pretrained(
    "fraud_model",
    export=True
)

tokenizer = AutoTokenizer.from_pretrained("fraud_model")

# Save ONNX model
model.save_pretrained("onnx_model")
tokenizer.save_pretrained("onnx_model")

print("ONNX model saved in onnx_model/")