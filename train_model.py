import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

# Load the dataset
df = pd.read_csv("triage_data.csv")

# Separate features (X) and targets (y)
X = df.drop(columns=["triage", "recommendedRole"])
y_triage = df["triage"]
y_role = df["recommendedRole"]

# Preprocess symptoms using TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_features=100) # Limit features to avoid sparsity
X_symptoms = tfidf_vectorizer.fit_transform(X["symptoms"]).toarray()
X_symptoms_df = pd.DataFrame(X_symptoms, columns=tfidf_vectorizer.get_feature_names_out())

# Combine numerical features and vectorized symptoms
X_numerical = X.drop(columns=["symptoms"])
X_processed = pd.concat([X_numerical, X_symptoms_df], axis=1)

# Encode target variables
le_triage = LabelEncoder()
y_triage_encoded = le_triage.fit_transform(y_triage)

le_role = LabelEncoder()
y_role_encoded = le_role.fit_transform(y_role)

# Split data for triage classification
X_train_triage, X_test_triage, y_train_triage, y_test_triage = train_test_split(
    X_processed, y_triage_encoded, test_size=0.2, random_state=42, stratify=y_triage_encoded
)

# Train Triage Classifier
triage_model = RandomForestClassifier(n_estimators=100, random_state=42)
triage_model.fit(X_train_triage, y_train_triage)

# Evaluate Triage Classifier
y_pred_triage = triage_model.predict(X_test_triage)
print("Triage Classification Report:")
print(classification_report(y_test_triage, y_pred_triage, target_names=le_triage.classes_))

# Split data for Role classification
X_train_role, X_test_role, y_train_role, y_test_role = train_test_split(
    X_processed, y_role_encoded, test_size=0.2, random_state=42, stratify=y_role_encoded
)

# Train Role Classifier
role_model = RandomForestClassifier(n_estimators=100, random_state=42)
role_model.fit(X_train_role, y_train_role)

# Evaluate Role Classifier
y_pred_role = role_model.predict(X_test_role)
print("\nRecommended Role Classification Report:")
print(classification_report(y_test_role, y_pred_role, target_names=le_role.classes_))

# Save models and encoders
joblib.dump(triage_model, "triage_model.joblib")
joblib.dump(role_model, "role_model.joblib")
joblib.dump(tfidf_vectorizer, "tfidf_vectorizer.joblib")
joblib.dump(le_triage, "le_triage.joblib")
joblib.dump(le_role, "le_role.joblib")

print("Models and encoders saved successfully.")