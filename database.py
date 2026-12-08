
import sqlite3
from pathlib import Path
from datetime import datetime


# Database path
ROOT = Path(__file__).resolve().parent
DATABASE_PATH = ROOT / "data" / "prediction_history.db"

DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)


# Create database table
def create_table():

    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_title TEXT,
            prediction TEXT NOT NULL,
            fraud_probability REAL NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


# Insert prediction into database
def insert_prediction(job_title, prediction, fraud_probability):

    create_table()

    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
        INSERT INTO predictions
        (job_title, prediction, fraud_probability, timestamp)
        VALUES (?, ?, ?, ?)
    """, (
        job_title,
        prediction,
        fraud_probability,
        timestamp
    ))

    conn.commit()
    conn.close()


# Fetch prediction history
def fetch_history():

    create_table()

    conn = sqlite3.connect(DATABASE_PATH)

    df_query = """
        SELECT
            id AS Prediction_ID,
            job_title AS Job_Title,
            prediction AS Prediction,
            fraud_probability AS Fraud_Probability,
            timestamp AS Timestamp
        FROM predictions
        ORDER BY id DESC
    """

    import pandas as pd

    df = pd.read_sql_query(df_query, conn)

    conn.close()

    return df


# Delete all prediction history
def delete_history():

    create_table()

    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()

    cursor.execute("DELETE FROM predictions")

    conn.commit()
    conn.close()


# Delete one prediction by ID
def delete_prediction(prediction_id):

    create_table()

    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "DELETE FROM predictions WHERE id = ?",
        (prediction_id,)
    )

    conn.commit()

    deleted = cursor.rowcount > 0

    conn.close()

    return deleted


# Test database
if __name__ == "__main__":

    create_table()

    print("Database created successfully!")
    print("Database location:", DATABASE_PATH)

    print("\nPrediction History:")
    print(fetch_history())
