import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("data.csv")

# Encode categorical columns
le_interest = LabelEncoder()
le_career = LabelEncoder()

data["Interest"] = le_interest.fit_transform(data["Interest"])
data["Career"] = le_career.fit_transform(data["Career"])

# Features and target
X = data[["Math", "Programming", "Communication", "Interest"]]
y = data["Career"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save model and encoders
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(le_interest, open("le_interest.pkl", "wb"))
pickle.dump(le_career, open("le_career.pkl", "wb"))

print("Model trained and saved successfully!")