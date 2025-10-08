import joblib
import pandas as pd

class SpecialityEnum:
    general = "general"
    cardiologist = "cardiologist"
    pulmonologist = "pulmonologist"
    dietitian = "dietitian"
    psychiatrist = "psychiatrist"
    neurologist = "neurologist"
    dermatologist = "dermatologist"
    gastroenterologist = "gastroenterologist"
    endocrinologist = "endocrinologist"
    orthopedic = "orthopedic"

ALLOWED_ROLES = [s for s in dir(SpecialityEnum) if not s.startswith('__')]

def rule_based_fallback(vitals: dict) -> dict:
    hr = float(vitals.get("heart_rate", 0))
    temp = float(vitals.get("temperature", 0))
    sys = float(vitals.get("systolic_bp", 0))
    dia = float(vitals.get("diastolic_bp", 0))

    if hr > 120 or temp > 39 or sys > 180 or dia > 110:
        return {
            "triage": "Red",
            "reason": "Critical vitals detected.",
            "advice": "Seek emergency care immediately.",
            "recommendedRole": "cardiologist",
        }
    if hr > 100 or temp > 38 or sys > 150 or dia > 95:
        return {
            "triage": "Orange",
            "reason": "Moderately abnormal vitals.",
            "advice": "Schedule urgent consultation within 24 hours.",
            "recommendedRole": "general",
        }
    if not all(
        vitals.get(f)
        for f in ["heart_rate", "systolic_bp", "diastolic_bp", "temperature"]
    ):
        return {
            "triage": "Yellow",
            "reason": "Incomplete vitals provided or concerning symptoms.",
            "advice": "Urgent hospital evaluation required.",
            "recommendedRole": "general",
        }
    return {
        "triage": "Green",
        "reason": "Vitals appear normal.",
        "advice": "Routine follow-up recommended.",
        "recommendedRole": "general",
    }


def classify_patient(vitals: dict) -> dict:
    try:
        # Load the trained models and encoders
        triage_model = joblib.load("triage_model.joblib")
        role_model = joblib.load("role_model.joblib")
        tfidf_vectorizer = joblib.load("tfidf_vectorizer.joblib")
        le_triage = joblib.load("le_triage.joblib")
        le_role = joblib.load("le_role.joblib")

        # Prepare input data for prediction
        input_df = pd.DataFrame([vitals])

        # Preprocess symptoms using the loaded TF-IDF vectorizer
        symptoms_vectorized = tfidf_vectorizer.transform(input_df["symptoms"]).toarray()
        symptoms_df = pd.DataFrame(symptoms_vectorized, columns=tfidf_vectorizer.get_feature_names_out())

        # Combine numerical features and vectorized symptoms
        numerical_features = input_df.drop(columns=["symptoms"])
        processed_input = pd.concat([numerical_features, symptoms_df], axis=1)

        # Ensure all columns from training are present, fill missing with 0
        # This is crucial if the input doesn't have all possible TF-IDF features
        # For simplicity, we'll assume the input has the expected numerical columns
        # and TF-IDF will handle new words by ignoring them if not in vocabulary
        
        # Get the columns that the model was trained on
        # This requires loading the original training data or saving the column list
        # For now, we'll assume the order and presence of numerical columns is consistent
        # A more robust solution would involve saving the column order from X_processed
        # and reindexing processed_input accordingly.
        
        # For demonstration, let's create a dummy DataFrame with all expected columns
        # based on the training script's output structure.
        # In a real scenario, you'd save X_processed.columns during training.
        
        # Dummy column list (replace with actual columns from training if available)
        # This is a simplified approach. A better way is to save the columns from X_processed
        # during training and load them here to ensure consistent feature order.
        
        # Let's assume the order of numerical features is fixed and TFIDF handles the rest
        # The `train_model.py` creates X_processed by concatenating numerical and symptoms_df.
        # We need to ensure `processed_input` has the same columns in the same order.
        
        # To make this robust, we should have saved the `X_processed.columns` during training.
        # For now, we'll rely on the order being consistent and fill missing TFIDF features.
        
        # Get the feature names from the TFIDF vectorizer
        tfidf_feature_names = tfidf_vectorizer.get_feature_names_out()
        
        # Create a list of all expected columns for the model
        expected_numerical_cols = ["heart_rate", "systolic_bp", "diastolic_bp", "temperature", "weight"]
        expected_columns = expected_numerical_cols + list(tfidf_feature_names)
        
        # Reindex the processed_input to match the expected columns, filling missing with 0
        processed_input = processed_input.reindex(columns=expected_columns, fill_value=0)

        # Predict triage and role
        triage_prediction_encoded = triage_model.predict(processed_input)[0]
        role_prediction_encoded = role_model.predict(processed_input)[0]

        # Decode predictions
        triage_result = le_triage.inverse_transform([triage_prediction_encoded])[0]
        role_result = le_role.inverse_transform([role_prediction_encoded])[0]

        # Construct the output dictionary
        return {
            "triage": triage_result,
            "reason": "Model prediction based on vitals and symptoms.",
            "advice": f"Consult a {role_result} for further evaluation.",
            "recommendedRole": role_result,
        }

    except Exception as e:
        print(f"[Fallback Triggered] Error during model prediction: {e}")
        return rule_based_fallback(vitals)

if __name__ == "__main__":
    # Example usage
    vitals_critical = {
        "heart_rate": 140,
        "systolic_bp": 190,
        "diastolic_bp": 120,
        "temperature": 39.5,
        "weight": 75,
        "symptoms": "Severe chest pain, shortness of breath",
    }

    vitals_normal = {
        "heart_rate": 72,
        "systolic_bp": 120,
        "diastolic_bp": 80,
        "temperature": 36.8,
        "weight": 70,
        "symptoms": "Mild headache, occasional cough",
    }

    vitals_incomplete = {
        "heart_rate": 80,
        "systolic_bp": 130,
        "symptoms": "Feeling unwell",
    }

    print("Testing critical vitals...")
    result1 = classify_patient(vitals_critical)
    print(result1)

    print("\nTesting normal vitals...")
    result2 = classify_patient(vitals_normal)
    print(result2)

    print("\nTesting incomplete vitals (should trigger fallback)...")
    result3 = classify_patient(vitals_incomplete)
    print(result3)

    vitals_specific_symptom = {
        "heart_rate": 85,
        "systolic_bp": 125,
        "diastolic_bp": 82,
        "temperature": 37.0,
        "weight": 65,
        "symptoms": "Persistent sadness, anxiety, mood swings",
    }
    print("\nTesting specific symptom for psychiatrist...")
    result4 = classify_patient(vitals_specific_symptom)
    print(result4)

    vitals_dermatologist_symptom = {
        "heart_rate": 70,
        "systolic_bp": 110,
        "diastolic_bp": 70,
        "temperature": 36.5,
        "weight": 60,
        "symptoms": "Skin rash with itching and redness",
    }
    print("\nTesting specific symptom for dermatologist...")
    result5 = classify_patient(vitals_dermatologist_symptom)
    print(result5)
