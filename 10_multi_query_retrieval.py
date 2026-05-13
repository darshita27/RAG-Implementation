from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import List

load_dotenv()

# Setup
persistent_directory = "db/chroma_db"
embedding_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)
llm = OllamaLLM(model="tinyllama")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

# Pydantic model for structured output
class QueryVariations(BaseModel):
    queries: List[str]
# ──────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ──────────────────────────────────────────────────────────────────

# Original query
original_query = "How does Tesla make money?"
print(f"Original Query: {original_query}\n")

# ──────────────────────────────────────────────────────────────────
# Step 1: Generate Multiple Query Variations
# ──────────────────────────────────────────────────────────────────


prompt = f"""
Generate 3 different variations of this query.

Original query: {original_query}

Return ONLY the queries as a numbered list.
"""

response = llm.invoke(prompt)

# Convert response → list
query_variations = [
    line.strip("123. ").strip()
    for line in response.split("\n")
    if line.strip()
][:3]

# ──────────────────────────────────────────────────────────────────
# Step 2: Search with Each Query Variation & Store Results
# ──────────────────────────────────────────────────────────────────

retriever = db.as_retriever(search_kwargs={"k": 5})  # Get more docs for better RRF
all_retrieval_results = []  # Store all results for RRF

for i, query in enumerate(query_variations, 1):
    print(f"\n=== RESULTS FOR QUERY {i}: {query} ===")
    
    docs = retriever.invoke(query)
    all_retrieval_results.append(docs)  # Store for RRF calculation
    
    print(f"Retrieved {len(docs)} documents:\n")
    
    for j, doc in enumerate(docs, 1):
        print(f"Document {j}:")
        print(f"{doc.page_content[:150]}...\n")
    
    print("-" * 50)

print("\n" + "="*60)
print("Multi-Query Retrieval Complete!")


# all_retrieval_results = [
#     [Doc1, Doc2, Doc3, Doc4, Doc5],  ← Query 1 results
#     [Doc2, Doc1, Doc6, Doc7, Doc3],  ← Query 2 results  
#     [Doc8, Doc2, Doc9, Doc10, Doc11] ← Query 3 results
# ]
from collections import defaultdict

def reciprocal_rank_fusion(results, k=60):
    scores = defaultdict(float)

    for docs in results:
        for rank, doc in enumerate(docs):
            scores[doc.page_content] += 1 / (rank + k)

    # Sort by score
    sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in sorted_docs]

# Apply RRF
final_results = reciprocal_rank_fusion(all_retrieval_results)

print("\n=== FINAL RANKED RESULTS (RRF) ===\n")
for i, doc in enumerate(final_results[:5], 1):
    print(f"{i}. {doc[:200]}...\n")