import pandas as pd
from scipy.stats import ks_2samp

# baseline distribution
train_probs = pd.read_csv("training_probabilities.csv")["fraud_probability"]

# simulate new predictions
live_probs = pd.read_csv("live_predictions.csv")["fraud_probability"]

ks_stat, p_value = ks_2samp(train_probs, live_probs)

print("KS Statistic:", ks_stat)
print("P-value:", p_value)

if p_value < 0.05:
    print("⚠ Data drift detected!")
else:
    print("No significant drift")