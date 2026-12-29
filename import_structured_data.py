from pathlib import Path

import pandas as pd

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from azure.identity import DeviceCodeCredential
from azure.keyvault.secrets import SecretClient


# Authenticate to Azure using the Udacity tenant.
credential = DeviceCodeCredential(
    tenant_id="9b7cbd77-6d6b-4879-8aba-63d7dfb18472"
)

# Connect to Azure Key Vault.
client = SecretClient(
    vault_url="https://multi-ai-agent-assistant.vault.azure.net/",
    credential=credential,
)

# Retrieve PostgreSQL credentials securely.
db_host = client.get_secret("structured-postgresql-host").value
db_name = client.get_secret("structured-postgresql-dbname").value
db_user = client.get_secret("structured-postgresql-user").value
db_password = client.get_secret("structured-postgresql-password").value

# Build the PostgreSQL connection configuration.
db_url = URL.create(
    drivername="postgresql+psycopg2",
    username=db_user,
    password=db_password,
    host=db_host,
    port=5432,
    database=db_name,
)

# Establish an encrypted PostgreSQL connection.
engine = create_engine(
    db_url,
    connect_args={"sslmode": "require"},
    pool_pre_ping=True,
)

# Locate the project's structured datasets.
data_dir = Path(__file__).resolve().parent / "data" / "structured"

# Import each CSV into a corresponding PostgreSQL table.
for csv_file in sorted(data_dir.glob("*.csv")):

    # Use the filename as the table name.
    table_name = csv_file.stem

    # Read the CSV file.
    df = pd.read_csv(csv_file)

    # Normalize column names for easier SQL queries.
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )

    # Create the table and insert its records.
    df.to_sql(
        name=table_name,
        con=engine,
        if_exists="fail",
        index=False,
        chunksize=500,
    )

    print(f"Imported {table_name}: {len(df)} rows")

# Release database connections.
engine.dispose()

print("Structured datasets imported successfully.")