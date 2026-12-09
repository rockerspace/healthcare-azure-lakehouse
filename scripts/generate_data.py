import numpy as np
import pandas as pd
from faker import Faker
from pathlib import Path

fake = Faker("en_US")
Faker.seed(42)
rng = np.random.default_rng(42)

out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

n_patients = 5000
n_providers = 150
n_encounters = 25000

departments = ["Cardiology", "Orthopedics", "General Medicine", "Neurology", "Oncology", "Pulmonology", "Emergency"]
base_cost = {"Cardiology": 2800, "Orthopedics": 2400, "General Medicine": 1500, "Neurology": 2600, "Oncology": 3500, "Pulmonology": 2000, "Emergency": 2200}
diagnoses = ["I50.9", "J44.1", "E11.9", "I10", "N18.9", "J18.9", "M16.9", "K92.2"]

birth_dates = [fake.date_of_birth(minimum_age=18, maximum_age=95) for _ in range(n_patients)]
patients = pd.DataFrame({
    "patient_id": [f"P{i:06d}" for i in range(n_patients)],
    "first_name": [fake.first_name() for _ in range(n_patients)],
    "last_name": [fake.last_name() for _ in range(n_patients)],
    "ssn": [fake.ssn() for _ in range(n_patients)],
    "phone": [fake.phone_number() for _ in range(n_patients)],
    "address": [fake.street_address() for _ in range(n_patients)],
    "birth_date": birth_dates,
    "gender": rng.choice(["F", "M"], n_patients),
    "chronic_conditions": rng.poisson(1.5, n_patients),
})
patients.loc[patients.sample(frac=0.01, random_state=3).index, "gender"] = None

providers = pd.DataFrame({
    "provider_id": [f"D{i:04d}" for i in range(n_providers)],
    "provider_name": [fake.name() for _ in range(n_providers)],
    "department": rng.choice(departments, n_providers),
})

idx = rng.integers(0, n_patients, n_encounters)
los = np.clip(rng.poisson(4, n_encounters) + 1, 1, 30)
dept = rng.choice(departments, n_encounters)
chronic = patients["chronic_conditions"].to_numpy()[idx]
age = 2026 - np.array([d.year for d in birth_dates])[idx]
score = -3.2 + 0.08 * los + 0.35 * chronic + 0.02 * (age - 60) + 0.5 * (dept == "Emergency")
readmitted = rng.random(n_encounters) < 1 / (1 + np.exp(-score))

admit = pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 1095, n_encounters), unit="D")
encounters = pd.DataFrame({
    "encounter_id": [f"E{i:07d}" for i in range(n_encounters)],
    "patient_id": patients["patient_id"].to_numpy()[idx],
    "provider_id": providers["provider_id"].to_numpy()[rng.integers(0, n_providers, n_encounters)],
    "department": dept,
    "primary_diagnosis": rng.choice(diagnoses, n_encounters),
    "admit_date": admit,
    "discharge_date": admit + pd.to_timedelta(los, unit="D"),
    "length_of_stay": los,
    "total_cost": np.round(los * np.array([base_cost[d] for d in dept]) * rng.normal(1, 0.15, n_encounters), 2),
    "readmitted_30d": readmitted.astype(int),
})
encounters.loc[encounters.sample(frac=0.01, random_state=2).index, "total_cost"] = None
encounters = pd.concat([encounters, encounters.sample(50, random_state=1)])

patients.to_csv(out / "patients.csv", index=False)
providers.to_csv(out / "providers.csv", index=False)
encounters.to_csv(out / "encounters.csv", index=False)

print("patients:", len(patients))
print("providers:", len(providers))
print("encounters:", len(encounters))
print("readmission rate:", round(float(readmitted.mean()), 3))
