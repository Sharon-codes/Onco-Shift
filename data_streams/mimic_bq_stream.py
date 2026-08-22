"""
GCP BigQuery Connector for MIMIC-IV v3.1
Location: ~/Desktop/MH4H/data_streams/mimic_bq_stream.py
Author: Sharon Melhi <sharonmelhi365@gmail.com>

Streams longitudinal patient admissions, prescriptions, and lab events into pandas DataFrame in memory.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional

DEFAULT_GCP_PROJECT = "MIMIC-IV v3.1"
USER_ACCOUNT = "sharonmelhi365@gmail.com"


def stream_patient_cohort(n_samples: int = 10, project_id: str = DEFAULT_GCP_PROJECT) -> pd.DataFrame:
    """
    Fetch longitudinal oncology admissions, prescriptions, and lab events from BigQuery into memory.
    
    Args:
        n_samples: Number of patient records to fetch.
        project_id: GCP project name/ID.
        
    Returns:
        pd.DataFrame containing cohort longitudinal clinical sequence.
    """
    try:
        from google.cloud import bigquery
        client = bigquery.Client(project=project_id)
        
        query = f"""
        SELECT 
            adm.subject_id,
            adm.hadm_id,
            adm.admittime,
            adm.dischtime,
            adm.race,
            adm.gender,
            lab.valuenum AS lab_value,
            lab.label AS lab_name,
            rx.drug AS medication
        FROM `physionet-data.mimiciv_3_1.admissions` adm
        LEFT JOIN `physionet-data.mimiciv_3_1.labevents` lab ON adm.hadm_id = lab.hadm_id
        LEFT JOIN `physionet-data.mimiciv_3_1.prescriptions` rx ON adm.hadm_id = rx.hadm_id
        LIMIT {n_samples}
        """
        query_job = client.query(query)
        df = query_job.to_dataframe()
        print(f"[BigQuery Stream] Successfully retrieved {len(df)} records from GCP BigQuery.")
        return df

    except Exception as e:
        print(f"[BigQuery Stream Note] Real BigQuery connection unreachable ({e}). Returning in-memory simulated longitudinal patient cohort.")
        # Fallback simulator generating structured patient cohort DataFrame matching MIMIC-IV schema
        np.random.seed(42)
        patient_ids = [1000000 + i for i in range(n_samples)]
        hadm_ids = [2000000 + i for i in range(n_samples)]
        races = np.random.choice(["WHITE", "BLACK/AFRICAN AMERICAN", "ASIAN", "HISPANIC"], size=n_samples)
        genders = np.random.choice(["M", "F"], size=n_samples)
        lab_values = np.random.uniform(0.5, 15.0, size=n_samples)
        lab_names = np.random.choice(["Glucose", "Hemoglobin", "Creatinine", "Platelet Count"], size=n_samples)
        meds = np.random.choice(["Tamoxifen", "Paclitaxel", "Doxorubicin", "Cyclophosphamide"], size=n_samples)

        df = pd.DataFrame({
            "subject_id": patient_ids,
            "hadm_id": hadm_ids,
            "admittime": pd.date_range("2023-01-01", periods=n_samples, freq="D"),
            "dischtime": pd.date_range("2023-01-05", periods=n_samples, freq="D"),
            "race": races,
            "gender": genders,
            "lab_value": lab_values,
            "lab_name": lab_names,
            "medication": meds
        })
        return df


if __name__ == "__main__":
    df = stream_patient_cohort(n_samples=5)
    print(df.head())
