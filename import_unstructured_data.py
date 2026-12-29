from pathlib import Path

import fitz
from pymongo import MongoClient

from azure.identity import DeviceCodeCredential
from azure.keyvault.secrets import SecretClient


# Authenticate using the Udacity Azure tenant.
credential = DeviceCodeCredential(
    tenant_id="9b7cbd77-6d6b-4879-8aba-63d7dfb18472"
)

# Connect to Azure Key Vault.
client = SecretClient(
    vault_url="https://multi-ai-agent-assistant.vault.azure.net/",
    credential=credential,
)

# Retrieve MongoDB connection details.
mongo_uri = client.get_secret("unstructured-url-mongo").value
db_name = client.get_secret("unstructured-db-name").value
collection_name = client.get_secret(
    "unstructured-collection-name"
).value

# Connect to the MongoDB-compatible Azure DocumentDB cluster.
mongo_client = MongoClient(
    mongo_uri,
    serverSelectionTimeoutMS=5000,
)

# Select the existing database and collection.
mongo_collection = mongo_client[db_name][collection_name]

# Locate the PDF files.
data_dir = Path(__file__).resolve().parent / "data" / "unstructured"

try:
    # Process each PDF in the unstructured dataset folder.
    for pdf_file in sorted(data_dir.glob("*.pdf")):

        # Open the PDF and extract text from every page.
        with fitz.open(pdf_file) as document:
            content = "\n".join(
                page.get_text("text")
                for page in document
            )

        # Skip PDFs without extractable text.
        if not content.strip():
            print(f"Skipped (no extractable text): {pdf_file.name}")
            continue

        # Store the extracted content and source filename.
        record = {
            "filename": pdf_file.name,
            "content": content,
        }

        # Update existing records instead of creating duplicates.
        mongo_collection.update_one(
            {"filename": pdf_file.name},
            {"$set": record},
            upsert=True,
        )

        print(f"Imported: {pdf_file.name}")

finally:
    # Release the database connection.
    mongo_client.close()

print("PDF import completed.")