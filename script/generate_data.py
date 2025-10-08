import pandas as pd
import numpy as np
import random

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

def rule_based_triage(vitals: dict) -> dict:
    hr = float(vitals.get("heart_rate", 0))
    temp = float(vitals.get("temperature", 0))
    sys = float(vitals.get("systolic_bp", 0))
    dia = float(vitals.get("diastolic_bp", 0))

    if hr > 120 or temp > 39 or sys > 180 or dia > 110:
        return {"triage": "Red", "recommendedRole": "cardiologist"}
    if hr > 100 or temp > 38 or sys > 150 or dia > 95:
        return {"triage": "Orange", "recommendedRole": "general"}
    if not all(
        vitals.get(f)
        for f in ["heart_rate", "systolic_bp", "diastolic_bp", "temperature"]
    ):
        return {"triage": "Yellow", "recommendedRole": "general"}
    return {"triage": "Green", "recommendedRole": "general"}

def generate_symptoms(triage_level: str, speciality: str) -> str:
    symptoms_map = {
        "Red": [
            "Severe chest pain, shortness of breath",
            "Sudden loss of consciousness, no pulse",
            "Extreme difficulty breathing, blue lips",
            "Uncontrolled bleeding from a major artery",
            "Severe head injury with loss of consciousness",
        ],
        "Orange": [
            "High fever, persistent cough, difficulty breathing",
            "Severe abdominal pain, vomiting, dehydration",
            "Sudden weakness on one side of the body, slurred speech",
            "Acute allergic reaction with swelling and rash",
            "Fracture with visible bone, severe pain",
        ],
        "Yellow": [
            "Persistent headache, blurred vision",
            "Moderate fever, body aches, fatigue",
            "Diarrhea and vomiting for more than 24 hours",
            "Sprained ankle, swelling, pain",
            "Skin rash with itching and redness",
        ],
        "Green": [
            "Mild headache, occasional cough",
            "Sore throat, runny nose",
            "Minor cut or bruise",
            "Seasonal allergies",
            "Routine check-up, no specific complaints",
        ],
    }
    
    speciality_symptoms = {
        "cardiologist": [
            "Chest pain, palpitations, shortness of breath",
            "Irregular heartbeat, dizziness",
            "Swelling in legs, fatigue",
        ],
        "pulmonologist": [
            "Chronic cough, wheezing, shortness of breath",
            "Difficulty breathing, chest tightness",
            "Frequent respiratory infections",
        ],
        "dietitian": [
            "Weight management issues, dietary restrictions",
            "Digestive problems, food intolerances",
            "Nutritional deficiencies",
        ],
        "psychiatrist": [
            "Persistent sadness, anxiety, mood swings",
            "Difficulty concentrating, sleep disturbances",
            "Hallucinations, delusions",
        ],
        "neurologist": [
            "Frequent headaches, migraines, dizziness",
            "Numbness, tingling, muscle weakness",
            "Memory loss, confusion, seizures",
        ],
        "dermatologist": [
            "Skin rash, itching, redness",
            "Acne, eczema, psoriasis",
            "Moles, skin lesions, hair loss",
        ],
        "gastroenterologist": [
            "Abdominal pain, bloating, indigestion",
            "Nausea, vomiting, diarrhea, constipation",
            "Heartburn, acid reflux, difficulty swallowing",
        ],
        "endocrinologist": [
            "Fatigue, weight changes, mood swings",
            "Increased thirst, frequent urination",
            "Thyroid problems, diabetes, hormonal imbalances",
        ],
        "orthopedic": [
            "Joint pain, stiffness, swelling",
            "Back pain, neck pain, muscle aches",
            "Fractures, sprains, dislocations",
        ],
        "general": [
            "General fatigue, malaise",
            "Routine check-up",
            "Mild cold symptoms",
        ]
    }

    base_symptom = random.choice(symptoms_map.get(triage_level, [""]))
    if speciality in speciality_symptoms and speciality != "general":
        speciality_specific = random.choice(speciality_symptoms[speciality])
        return f"{base_symptom}. {speciality_specific}"
    return base_symptom

def generate_data(num_samples=1000):
    data = []
    for _ in range(num_samples):
        hr = random.randint(60, 150)
        sys = random.randint(90, 200)
        dia = random.randint(60, 130)
        temp = round(random.uniform(36.0, 40.0), 1)
        weight = random.randint(40, 120)

        vitals = {
            "heart_rate": hr,
            "systolic_bp": sys,
            "diastolic_bp": dia,
            "temperature": temp,
            "weight": weight,
        }

        triage_info = rule_based_triage(vitals)
        triage_level = triage_info["triage"]
        recommended_role = triage_info["recommendedRole"]
        
        # Introduce some randomness for recommendedRole to diversify the dataset
        if random.random() < 0.3: # 30% chance to pick a random speciality
            recommended_role = random.choice(ALLOWED_ROLES)

        symptoms = generate_symptoms(triage_level, recommended_role)

        data.append({
            "heart_rate": hr,
            "systolic_bp": sys,
            "diastolic_bp": dia,
            "temperature": temp,
            "weight": weight,
            "symptoms": symptoms,
            "triage": triage_level,
            "recommendedRole": recommended_role,
        })
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = generate_data(2000) # Generate 2000 samples
    df.to_csv("triage_data.csv", index=False)
    print("Synthetic triage data generated and saved to triage_data.csv")
    print(df.head())