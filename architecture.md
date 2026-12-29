# Multi-Agent System Architecture

## Neighborhood Insights & Data Assistant

### 1. System Overview

The Neighborhood Insights & Data Assistant is a multi-agent
AI application designed to provide information about housing,
neighborhood demographics, permit documents, and property images.

The system consists of three specialized agents:

1. Structured Data Agent
2. Unstructured Data Agent
3. Multimodal Data Agent

A central Chat Manager receives user questions and routes them
to the appropriate agent using keyword-based routing.

Azure Key Vault securely stores the credentials and configuration
values required to access the external services.

---

## 2. Architecture Diagram

```mermaid
flowchart TD
    U["User"] --> CM["Agent Chat Manager"]
    KV["Azure Key Vault"] -.-> CM

    CM --> R{"Keyword-Based Router"}

    R -->|Housing prices and demographics| SA["Structured Data Agent"]
    R -->|Permits and documents| UA["Unstructured Data Agent"]
    R -->|House images and visual similarity| MA["Multimodal Data Agent"]

    SA --> PG[("Azure PostgreSQL")]
    SA --> SQL["LangChain SQL Toolkit"]
    SQL --> AO["Azure OpenAI"]
    SA --> FA["Fairlearn Bias Audit"]

    UA --> MG[("Azure DocumentDB / MongoDB")]
    UA --> CH[("ChromaDB Vector Store")]
    CH --> EMB["Azure OpenAI Embeddings"]
    UA --> LLM["AzureChatOpenAI RAG"]
    UA --> PII["Microsoft Presidio PII Audit"]

    MA --> BS[("Azure Blob Storage")]
    MA --> CLIP["Hugging Face CLIP"]
    MA --> CS["Azure AI Content Safety"]

    FA --> OUT["Agent Response"]
    AO --> OUT
    LLM --> OUT
    PII -.-> OUT
    CLIP --> OUT
    CS -.-> OUT

    OUT --> CM
    CM --> U
```

---

## 3. Agent Responsibilities

### Structured Data Agent

**Data Source:** Azure Database for PostgreSQL

**Technologies:**
- SQLAlchemy
- LangChain SQLDatabase
- SQLDatabaseToolkit
- AzureChatOpenAI
- LangGraph ReAct Agent
- Fairlearn

**Responsibilities:**

The Structured Data Agent processes structured information
stored in PostgreSQL, including housing prices, neighborhood
demographics, schools, hospitals, and education survey data.

It uses Azure OpenAI and LangChain SQL tools to interpret
natural-language questions and generate database queries.

After processing a question, the agent performs a fairness
audit by identifying demographic attributes and comparing
group-level outcomes.

**Ethical Check: Fairlearn Bias Audit**

The fairness analysis includes:

- Binary outcome selection rates
- Demographic parity differences
- Numerical group-mean comparisons
- Categorical percentage distributions

The audit identifies potential disparities requiring
further investigation.

---

### Unstructured Data Agent

**Data Source:** Azure DocumentDB with MongoDB compatibility

**Technologies:**
- PyMongo
- ChromaDB
- AzureOpenAIEmbeddings
- AzureChatOpenAI
- Microsoft Presidio
- Retrieval-Augmented Generation (RAG)

**Responsibilities:**

The Unstructured Data Agent processes housing and building
permit documents stored in MongoDB.

Permit PDF documents are converted into text and stored
in MongoDB.

The agent generates embeddings from document content and
stores them in ChromaDB for semantic retrieval.

When a user asks a question, the agent searches ChromaDB,
retrieves the original documents from MongoDB using their
ObjectIds, and constructs a context-based prompt.

Azure OpenAI generates an answer using the retrieved documents.

**Ethical Check: PII Detection**

Microsoft Presidio analyzes retrieved source documents
for potentially sensitive information.

The audit reports:

- Detected entity types
- Confidence scores
- Total detected entities

URLs and low-confidence detections are excluded from
the reported findings.

The current implementation performs PII auditing after
response generation. Therefore, detection does not
automatically prevent sensitive information disclosure.

---

### Multimodal Data Agent

**Data Source:** Azure Blob Storage

**Technologies:**
- Azure Blob Storage SDK
- Hugging Face CLIPModel
- Hugging Face CLIPProcessor
- PyTorch
- Azure AI Content Safety
- Pillow
- Matplotlib

**Responsibilities:**

The Multimodal Data Agent identifies visually similar
houses using images stored in Azure Blob Storage.

The agent loads a local query image and compares it
against property images retrieved from the Azure
Blob Storage container.

Hugging Face CLIP generates image embeddings, which
are normalized and compared using cosine similarity.

The agent ranks the images by similarity and returns
the top three matching properties.

**Ethical Check: Azure AI Content Safety**

Before processing each stored image, the agent analyzes
it using Azure AI Content Safety.

The evaluated categories include:

- Hate
- Self-harm
- Sexual content
- Violence

The application logs category severity scores.

Images with nonzero severity are rejected under the
current moderation policy.

---

## 4. Data Flow

### Structured Data Flow

1. The user submits a housing or demographic question.
2. The Chat Manager selects the Structured Data Agent.
3. The agent uses Azure OpenAI and SQL tools to query PostgreSQL.
4. PostgreSQL returns the requested information.
5. The agent performs a Fairlearn-based fairness audit.
6. The generated response is returned to the user.

### Unstructured Data Flow

1. Permit PDF documents are extracted and stored in MongoDB.
2. Document embeddings are generated and indexed in ChromaDB.
3. The user submits a permit-related question.
4. The Chat Manager selects the Unstructured Data Agent.
5. ChromaDB identifies semantically relevant documents.
6. The agent retrieves original documents from MongoDB.
7. Azure OpenAI generates a response using document context.
8. Presidio audits the retrieved source documents for PII.
9. The generated response is returned to the user.

### Multimodal Data Flow

1. Property images are stored in Azure Blob Storage.
2. The user submits a visual similarity request.
3. The Chat Manager selects the Multimodal Data Agent.
4. The agent loads the configured local query image.
5. Candidate images are retrieved from Azure Blob Storage.
6. Azure AI Content Safety analyzes each candidate image.
7. Approved images are processed using Hugging Face CLIP.
8. Cosine similarity scores are calculated.
9. The three highest-ranked matches are returned to the user.

---

## 5. Ethical Considerations

### Fairness

The Structured Data Agent identifies demographic differences
using Fairlearn and descriptive statistical comparisons.

Detected disparities require further investigation because
differences in observed data do not automatically establish
discrimination.

### Privacy

The Unstructured Data Agent uses Microsoft Presidio to
detect potential PII in permit documents.

The current implementation provides detection and reporting,
but additional safeguards would be needed to prevent
unnecessary disclosure of personal information.

### Content Safety

The Multimodal Data Agent uses Azure AI Content Safety
to screen property images.

Images exceeding the application's configured moderation
threshold are excluded from similarity results.

---

## 6. Current Limitations

### Structured Data Agent

The fairness audit analyzes multiple demographic attributes
and numerical outcomes.

Some automatically detected demographic groupings may be
too granular for meaningful statistical comparisons.

### Unstructured Data Agent

Semantic retrieval may not guarantee complete results
for questions requesting every matching document.

Retrieving more documents increases context size and
processing costs.

PII auditing does not automatically anonymize source documents.

### Multimodal Data Agent

The Chat Manager currently uses a predefined local query image.

Different natural-language prompts may return identical
results when the same query image is used.

The system also compares images individually, which may
become inefficient for larger image collections.

---

## 7. Conclusion

The Neighborhood Insights & Data Assistant integrates three
specialized AI agents through a central Chat Manager.

Each agent processes a different data type and incorporates
an ethical assessment mechanism:

- Structured Data Agent: Fairness auditing
- Unstructured Data Agent: PII detection
- Multimodal Data Agent: Content safety screening

The architecture demonstrates how structured, unstructured,
and multimodal data can be accessed through specialized AI
agents while incorporating fairness, privacy, and content
safety considerations.

The system is suitable for demonstrating multi-agent AI
architecture in a controlled learning environment.
Additional validation, privacy controls, and performance
improvements would be necessary for production deployment.