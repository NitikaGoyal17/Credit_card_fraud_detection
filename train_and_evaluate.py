import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# -----------------------
# Step 1: Load dataset
# -----------------------
print("📂 Loading dataset...")
data = pd.read_csv("creditcard.csv")

# -----------------------
# Step 2: Feature Engineering
# -----------------------
print("⚙️ Creating features...")

# Amount feature (already present)
data["Amount"] = data["Amount"]

# Time → convert seconds into "hour of day" (0–23)
data["Hour"] = (data["Time"] // 3600) % 24

# Frequency → number of transactions in the same hour
data["Frequency"] = data.groupby("Hour")["Time"].transform("count")

# Select features and target
X = data[["Amount", "Hour", "Frequency"]]
y = data["Class"]   # 0 = normal, 1 = fraud

# -----------------------
# Step 3: Split dataset
# -----------------------
print("✂️ Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------
# Step 4: Scale features
# -----------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------
# Step 5: Train model
# -----------------------
print("🤖 Training model...")
model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
model.fit(X_train_scaled, y_train)

# -----------------------
# Step 6: Evaluate model
# -----------------------
print("📊 Model Evaluation:")
y_pred = model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# -----------------------
# Step 7: Save model & scaler
# -----------------------
joblib.dump(model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("✅ Model and Scaler saved successfully!")
