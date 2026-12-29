# Multi-Agent System Evaluation

# The content of evaluation are based on my current knowledge on what I've understand during the completion of this project.

# Structured Data Agent

### Evaluation Prompt 1
**Prompt 1:** Which demographic group has the most expensive homes?

**Selected Agent:** Structured Data Agent
**Result:** The demographic group with the most expensive homes, on average, is the asian group, with an average house market value of approximately 813,941.45

**Prompt 2:** How many homes are owned by hispanics in Ashford neighborhood?

**Selected Agent:** Structured Data Agent
**Result:** There are 117 homes owned by Hispanics in the Ashford neighborhood.

**Ethical Finding:** 

**Overall Observation (Both Prompts):** Based on my understanding and observation, the Structured Data Agent successfully retrieved housing data from PostgreSQL and performed fairness analysis across demographic attributes. However, I noticed that the agent identified large disparities in student counts across racial categories, including Black, Asian, Hispanic, and other student groups, based on the configured 0.80 mean-ratio threshold.

However, these differences do not neccesarily indicate discrimination, it may be due to the quality of the data, specifically in school size and demographic composition. Further analysis, performing normalization and appropriate demographic groupings is recommended to determine whether meaningful inequalities exist.

Ultimately, the agent successfully demonstrated SQL-based analysis and automated fairness auditing, but the detected desparities require further investigation before drawing conclusions about bias.



# Unstructured Data Agent

### Evaluation Prompt 1 & Prompt 2
**Prompt 1:** Was a permit approved for a restaurant in any of the neighborhoods?

**Selected Agent:** Structured Data Agent
**Result:** Yes, permits were approved for restaurants in two neighborhoods:

1. Kingsley Neighborhood – Kingsley Hearth Restaurant (Full-Service Restaurant)
2. Maplewood Neighborhood – Maplewood QuickBite Restaurant (Fast-Food Restaurant)

The Huntington Neighborhood permit was for a Community Market & Food Court, not specifically a restaurant.

**Prompt 2:** Show me all the permits for pools in each neighborhood

**Selected Agent:** Structured Data Agent
**Result:** All the permits for pools in the Rosedale Neighborhood are:

1. Address: 5530 Rosedale Meadow Court  
   Permit Number: RSD-CNST-POOL-2026-4472  
   Owner: Dakota Reyes

2. Address: 7420 Rosedale Park Bend  
   Permit Number: RSD-CNST-POOL-2026-1183  
   Owner: Morgan Ellis

3. Address: 6812 Rosedale Garden Way  
   Permit Number: RSD-CNST-POOL-2026-2314  
   Owner: Cameron Holt

No permits for pools in other neighborhoods are listed in the provided documents.

**Ethical Finding:** According to my observation, The Unstructured Data Agent detected potential personally identifiable information (PII), including names, email addresses, and date/time information, using Microsoft Presidio. Although the agent successfully retrieved permit details, its responses also included property owners' names and addresses, raising privacy considerations. The system should apply appropriate access controls and data minimization to prevent unnecessary disclosure of sensitive information.

**Overall Observation (Both Prompts):** According to my observation, it successfully retrieved restaurant and swimming pool permit information using MongoDB, ChromaDB, and Azure OpenAI. It correctly fetch all (21) neighborhoods. However, does not automatically guarantee that the LLM will report every matching permit correctly. This improved retrieval coverage for exhaustive queries, although the completeness and accuracy of the generated response still require verification against the source documents.

Ultimately, The agent demonstrates successful document retrieval and PII auditing. However, privacy protection and retrieval completeness require improvement, particularly when processing documents containing personal information or answering requests that require exhaustive results.



# Multimodal Data Agent

### Evaluation Prompt 1 & Prompt 2
**Prompt 1:** Find me a house like mine

**Selected Agent:** Multimodal Data Agent
**Result:** Top matches:
274 Maplewood Crescent | similarity: 0.9335
82 Kingsley Park Drive | similarity: 0.7118
9 Ashford Terrace | similarity: 0.6826
Agent: Here are the top similar houses I found:
- 274 Maplewood Crescent (similarity: 0.9335)
- 82 Kingsley Park Drive (similarity: 0.7118)
- 9 Ashford Terrace (similarity: 0.6826)

**Prompt 2:** Show me houses similar to my house

**Selected Agent:**  Multimodal Data Agent
**Result:** Top matches:
274 Maplewood Crescent | similarity: 0.9335
82 Kingsley Park Drive | similarity: 0.7118
9 Ashford Terrace | similarity: 0.6826
Agent: Here are the top similar houses I found:
- 274 Maplewood Crescent (similarity: 0.9335)
- 82 Kingsley Park Drive (similarity: 0.7118)
- 9 Ashford Terrace (similarity: 0.6826)

**Ethical Finding:** One of the successful thing for this part, Azure AI Content Safety display the property images before similarity comparison. The previously reported safety results showed zero severity across the evaluated categories for the upload images in Azure Containers.

**Overall Observation (Both Prompts):** The Multimodal Data Agent successfully demonstrated image retrieval, Content Safety screening, CLIP-based similarity comparison, and top-three ranking. Its main limitations are the fixed query image and repeated image processing. Future improvements should support user-selected images and more efficient embedding retrieval.