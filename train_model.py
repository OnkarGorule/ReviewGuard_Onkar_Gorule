import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
import torch

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
df = pd.read_csv("reviews_dataset.csv")

# Optional: balance the dataset using oversampling
fraud_df = df[df['is_fraud'] == 1]
nonfraud_df = df[df['is_fraud'] == 0]

# Simple oversampling
nonfraud_sample = nonfraud_df.sample(n=len(fraud_df)*19, replace=False, random_state=42)
df_balanced = pd.concat([fraud_df, nonfraud_sample]).sample(frac=1, random_state=42)

print("Balanced dataset size:", len(df_balanced))

# -----------------------------
# 2️⃣ Train / Test Split
# -----------------------------
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df_balanced['text'].tolist(),
    df_balanced['is_fraud'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df_balanced['is_fraud']
)

# -----------------------------
# 3️⃣ Tokenizer & Dataset
# -----------------------------
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)

class ReviewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

train_dataset = ReviewsDataset(train_encodings, train_labels)
test_dataset = ReviewsDataset(test_encodings, test_labels)

# -----------------------------
# 4️⃣ Model & Training
# -----------------------------
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=50,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

trainer.train()

# -----------------------------
# 5️⃣ Save Model & Tokenizer
# -----------------------------
model.save_pretrained("fraud_model")
tokenizer.save_pretrained("fraud_model")
print("Model and tokenizer saved in fraud_model/")

# -----------------------------
# 6️⃣ Evaluation: F1 / AUC
# -----------------------------
predictions = trainer.predict(test_dataset)
y_true = predictions.label_ids
y_pred = np.argmax(predictions.predictions, axis=1)
probabilities = predictions.predictions[:,1]

print("\nClassification Report:\n", classification_report(y_true, y_pred))
auc = roc_auc_score(y_true, probabilities)
print("ROC-AUC:", auc)

# Save probabilities for drift monitoring
pd.DataFrame({"fraud_probability": probabilities}).to_csv("training_probabilities.csv", index=False)
print("Training probabilities saved for KS drift monitoring.")