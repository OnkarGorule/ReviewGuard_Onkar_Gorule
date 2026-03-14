import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from faker import Faker
import random
fake = Faker()
np.random.seed(42)
n_reviews = 50000
fraud_rate = 0.05 # 5% fraud for imbalance
data = []
start = datetime(2024, 1, 1)
for i in range(n_reviews):
    user_id = random.randint(1, 10000)
    post_date = start + timedelta(days=random.randint(0, 365))
    velocity = np.random.poisson(2) # Avg 2 posts/day; fraud >5
    is_fraud = random.random() < fraud_rate
    
    if is_fraud:
        text = fake.sentence(nb_words=15, ext_word_list=["amazing", "best ever", "5 stars"]) * random.randint(2, 4) # Repetitive spam
        rating = 5
        velocity = np.random.poisson(8) # High velocity for fraud
    
    else:
        text = fake.paragraph(nb_sentences=3)
        rating = random.randint(1, 5)
        
    data.append({
        'review_id': i + 1,
        'user_id': user_id,
        'text': text,
        'rating': rating,
        'velocity': velocity,
        'timestamp': post_date.isoformat(),
        'is_fraud': is_fraud # Ground truth for training
        })

df = pd.DataFrame(data)
df.to_csv('reviews_dataset.csv', index=False)
print(f"Generated {n_reviews} reviews (fraud: {df['is_fraud'].sum()})")