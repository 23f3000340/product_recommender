# Basic RAG Pipeline for SHL Assessment Recommender

Complete, production-ready code to validate your Chroma vector DB.

---

## 1. Installation & Setup

```bash
pip install chroma-client boto3 python-dotenv requests pandas
```

### Environment Setup (`.env`)
```
AWS_REGION=us-east-1
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
CHROMA_DB_PATH=./chroma_data
```

---

## 2. Core RAG Pipeline (`rag_pipeline.py`)

```python
import os
import json
import boto3
import chromadb
from typing import List, Dict, Optional
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class SHLRAGPipeline:
    """
    Basic RAG Pipeline for SHL Assessment Recommender
    - Retrieves from Chroma DB
    - Reranks with Amazon Nova LLM
    """
    
    def __init__(self, chroma_db_path: str = "./chroma_data"):
        """Initialize Chroma client and Bedrock LLM"""
        
        # Initialize Chroma
        self.chroma_client = chromadb.PersistentClient(path=chroma_db_path)
        self.collection = self.chroma_client.get_collection(
            name="shl_assessments",  # Match your collection name
            include=["embeddings", "documents", "metadatas"]
        )
        
        logger.info(f"✅ Chroma DB loaded. Total documents: {self.collection.count()}")
        
        # Initialize AWS Bedrock client
        self.bedrock = boto3.client(
            'bedrock-runtime',
            region_name=os.getenv('AWS_REGION', 'us-east-1')
        )
        
        logger.info("✅ AWS Bedrock initialized")
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        Retrieve top-k assessments from Chroma using semantic similarity
        
        Args:
            query: Natural language query
            top_k: Number of results to retrieve
            
        Returns:
            List of assessment documents with metadata
        """
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            
            # Parse results
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            
            # Convert distances to similarity scores (1 - distance for cosine)
            assessments = []
            for doc, metadata, distance in zip(documents, metadatas, distances):
                # Chroma uses L2 distance; convert to similarity score
                similarity_score = 1 / (1 + distance)  # Simple conversion
                
                assessments.append({
                    "name": metadata.get("name", "Unknown"),
                    "id": metadata.get("id", "Unknown"),
                    "description": doc,
                    "url": metadata.get("url", ""),
                    "type": metadata.get("type", "Unknown"),  # K or P
                    "domain": metadata.get("domain", "Unknown"),
                    "similarity_score": round(similarity_score, 4),
                    "distance": round(distance, 4)
                })
            
            logger.info(f"✅ Retrieved {len(assessments)} assessments from Chroma")
            return assessments
        
        except Exception as e:
            logger.error(f"❌ Retrieval failed: {str(e)}")
            return []
    
    def rerank_with_nova(self, query: str, assessments: List[Dict], top_k: int = 5) -> List[Dict]:
        """
        Rerank retrieved assessments using Amazon Nova LLM
        
        Args:
            query: Original query
            assessments: List of retrieved assessments
            top_k: Final number of results
            
        Returns:
            Reranked top-k assessments
        """
        if not assessments:
            return []
        
        # Build prompt for Nova
        assessment_list = "\n".join([
            f"{i+1}. {a['name']} (ID: {a['id']}, Type: {a['type']})\n   Description: {a['description'][:100]}..."
            for i, a in enumerate(assessments[:10])  # Top 10 for reranking
        ])
        
        prompt = f"""You are an expert in hiring assessments. Given the following query and list of assessments, rank them by relevance (most relevant first).

Query: {query}

Assessments:
{assessment_list}

Return ONLY a JSON array with the ranking order. Format:
[{{"id": "SHL_XXXX", "name": "Assessment Name", "rank": 1, "reason": "brief reason"}}]

Be strict about relevance. Only return the most relevant assessments."""
        
        try:
            # Call Amazon Nova via Bedrock
            response = self.bedrock.invoke_model(
                modelId="amazon.nova-pro-v1:0",  # Using pro model for better ranking
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "max_tokens": 500,
                    "temperature": 0.3  # Low temp for deterministic ranking
                })
            )
            
            # Parse response
            response_body = json.loads(response.get("body").read())
            assistant_message = response_body.get("content", [{}])[0].get("text", "")
            
            # Extract JSON from response
            import re
            json_match = re.search(r'\[.*\]', assistant_message, re.DOTALL)
            if json_match:
                ranked_data = json.loads(json_match.group())
                
                # Map back to full assessment data
                id_to_assessment = {a["id"]: a for a in assessments}
                reranked = []
                for item in ranked_data:
                    if item.get("id") in id_to_assessment:
                        assessment = id_to_assessment[item["id"]].copy()
                        assessment["rerank_reason"] = item.get("reason", "")
                        reranked.append(assessment)
                
                logger.info(f"✅ Reranked {len(reranked)} assessments with Nova")
                return reranked[:top_k]
        
        except Exception as e:
            logger.error(f"⚠️ Reranking failed: {str(e)}. Returning original order.")
        
        # Fallback: return by similarity score if reranking fails
        return sorted(assessments, key=lambda x: x["similarity_score"], reverse=True)[:top_k]
    
    def recommend(self, query: str, top_k: int = 5, use_reranking: bool = True) -> List[Dict]:
        """
        End-to-end recommendation pipeline
        
        Args:
            query: Natural language query
            top_k: Number of final recommendations
            use_reranking: Whether to use LLM reranking
            
        Returns:
            Final recommended assessments
        """
        logger.info(f"\n📝 Processing query: {query}\n")
        
        # Step 1: Retrieve
        logger.info("Step 1: Retrieving similar assessments...")
        retrieved = self.retrieve(query, top_k=20)  # Retrieve more to rerank
        
        if not retrieved:
            logger.error("No assessments retrieved!")
            return []
        
        logger.info(f"Retrieved {len(retrieved)} candidates")
        print("\n🔍 Initial Retrieval (Top 5):")
        for i, a in enumerate(retrieved[:5], 1):
            print(f"  {i}. {a['name']} (Score: {a['similarity_score']}) - Type: {a['type']}")
        
        # Step 2: Rerank (optional)
        if use_reranking:
            logger.info("\nStep 2: Reranking with Amazon Nova...")
            final = self.rerank_with_nova(query, retrieved, top_k=top_k)
        else:
            final = retrieved[:top_k]
        
        logger.info(f"\n✅ Final Recommendations ({len(final)} results):")
        for i, a in enumerate(final, 1):
            print(f"\n  {i}. {a['name']}")
            print(f"     ID: {a['id']}")
            print(f"     Type: {a['type']} | Domain: {a['domain']}")
            print(f"     URL: {a['url']}")
            print(f"     Similarity: {a['similarity_score']}")
            if "rerank_reason" in a:
                print(f"     Reason: {a['rerank_reason']}")
        
        return final
    
    def validate_db(self) -> Dict:
        """
        Validate Chroma DB integrity and statistics
        
        Returns:
            Validation report
        """
        try:
            logger.info("\n🔍 Validating Chroma DB...\n")
            
            # Get collection stats
            count = self.collection.count()
            
            # Sample a few records
            sample = self.collection.get(limit=5, include=["documents", "metadatas"])
            
            logger.info(f"✅ Total assessments: {count}")
            logger.info(f"✅ Sample metadata keys: {list(sample['metadatas'][0].keys()) if sample['metadatas'] else 'None'}")
            
            # Check for missing fields
            missing_fields = {
                "name": 0,
                "url": 0,
                "type": 0,
                "domain": 0
            }
            
            for metadata in sample['metadatas']:
                for field in missing_fields:
                    if not metadata.get(field):
                        missing_fields[field] += 1
            
            logger.info(f"\n📊 Field Coverage:")
            for field, missing_count in missing_fields.items():
                coverage = f"{((len(sample['metadatas']) - missing_count) / len(sample['metadatas']) * 100):.1f}%"
                logger.info(f"  {field}: {coverage}")
            
            report = {
                "total_assessments": count,
                "sample_size": len(sample['metadatas']),
                "missing_fields": missing_fields,
                "status": "✅ VALID" if count > 0 else "❌ EMPTY"
            }
            
            return report
        
        except Exception as e:
            logger.error(f"❌ Validation failed: {str(e)}")
            return {"status": "❌ VALIDATION FAILED", "error": str(e)}


def main():
    """Example usage"""
    
    # Initialize pipeline
    pipeline = SHLRAGPipeline(chroma_db_path="./chroma_data")
    
    # Validate DB
    print("\n" + "="*60)
    print("DATABASE VALIDATION")
    print("="*60)
    validation_report = pipeline.validate_db()
    print(json.dumps(validation_report, indent=2))
    
    # Test queries
    test_queries = [
        "Java developer with strong communication skills",
        "Project manager looking for leadership assessments",
        "Data scientist position requiring technical proficiency",
        "HR specialist for talent management",
        "Sales executive with customer interaction focus"
    ]
    
    print("\n" + "="*60)
    print("TESTING RECOMMENDATIONS")
    print("="*60)
    
    for query in test_queries[:2]:  # Test first 2
        print("\n" + "="*60)
        recommendations = pipeline.recommend(
            query=query,
            top_k=5,
            use_reranking=True
        )
        print("="*60)


if __name__ == "__main__":
    main()
```

---

## 3. Validation Script (`validate_db.py`)

```python
"""
Quick validation script to check Chroma DB quality
"""

import chromadb
import pandas as pd
from collections import Counter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def validate_chroma_db(db_path: str = "./chroma_data"):
    """Comprehensive DB validation"""
    
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_collection(
        name="shl_assessments",
        include=["documents", "metadatas"]
    )
    
    # Fetch all records
    all_data = collection.get(limit=None, include=["documents", "metadatas"])
    
    print(f"\n📊 Database Statistics")
    print("="*50)
    print(f"Total Assessments: {len(all_data['metadatas'])}")
    
    # Metadata analysis
    type_counts = Counter([m.get("type", "MISSING") for m in all_data['metadatas']])
    domain_counts = Counter([m.get("domain", "MISSING") for m in all_data['metadatas']])
    
    print(f"\n🏷️ Assessment Types:")
    for typ, count in type_counts.most_common():
        print(f"  {typ}: {count}")
    
    print(f"\n🎯 Domains:")
    for domain, count in domain_counts.most_common(10):
        print(f"  {domain}: {count}")
    
    # Quality checks
    print(f"\n✅ Quality Checks:")
    
    records_with_url = sum(1 for m in all_data['metadatas'] if m.get("url"))
    records_with_name = sum(1 for m in all_data['metadatas'] if m.get("name"))
    records_with_type = sum(1 for m in all_data['metadatas'] if m.get("type"))
    
    print(f"  URLs present: {records_with_url}/{len(all_data['metadatas'])} ({records_with_url/len(all_data['metadatas'])*100:.1f}%)")
    print(f"  Names present: {records_with_name}/{len(all_data['metadatas'])} ({records_with_name/len(all_data['metadatas'])*100:.1f}%)")
    print(f"  Types present: {records_with_type}/{len(all_data['metadatas'])} ({records_with_type/len(all_data['metadatas'])*100:.1f}%)")
    
    # Sample assessments
    print(f"\n📋 Sample Assessments:")
    for i, (doc, meta) in enumerate(zip(all_data['documents'][:3], all_data['metadatas'][:3])):
        print(f"\n  {i+1}. {meta.get('name', 'UNKNOWN')}")
        print(f"     ID: {meta.get('id', 'UNKNOWN')}")
        print(f"     Type: {meta.get('type', 'UNKNOWN')}")
        print(f"     Domain: {meta.get('domain', 'UNKNOWN')}")
        print(f"     Description: {doc[:80]}...")


if __name__ == "__main__":
    validate_chroma_db()
```

---

## 4. Test Queries (`test_queries.py`)

```python
"""
Test the RAG pipeline with various queries
"""

from rag_pipeline import SHLRAGPipeline
import json

def test_rag_pipeline():
    """Run comprehensive tests"""
    
    pipeline = SHLRAGPipeline()
    
    # Test scenarios
    test_cases = [
        {
            "name": "Technical + Soft Skills",
            "query": "Looking for assessments for a Java software engineer who needs strong communication and teamwork skills"
        },
        {
            "name": "Behavioral Focus",
            "query": "HR Manager position requiring leadership, organizational skills, and cultural fit assessment"
        },
        {
            "name": "Domain Specific",
            "query": "Data analyst with SQL and Python knowledge, needs attention to detail evaluation"
        },
        {
            "name": "Short Query",
            "query": "Project manager"
        },
        {
            "name": "Specific Role",
            "query": "Sales executive with customer interaction and negotiation focus"
        }
    ]
    
    results = []
    
    for test in test_cases:
        print(f"\n{'='*70}")
        print(f"TEST: {test['name']}")
        print(f"Query: {test['query']}")
        print(f"{'='*70}")
        
        recommendations = pipeline.recommend(
            query=test['query'],
            top_k=5,
            use_reranking=False  # Set to True after validating without reranking
        )
        
        test_result = {
            "test_name": test['name'],
            "query": test['query'],
            "recommendations": [
                {
                    "name": r['name'],
                    "id": r['id'],
                    "type": r['type'],
                    "similarity_score": r['similarity_score']
                }
                for r in recommendations
            ]
        }
        
        results.append(test_result)
    
    # Save results
    with open("test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✅ Test results saved to test_results.json")


if __name__ == "__main__":
    test_rag_pipeline()
```

---

## 5. Quick Start

### Run Database Validation
```bash
python validate_db.py
```

### Run Basic RAG Pipeline
```bash
python rag_pipeline.py
```

### Run Test Suite
```bash
python test_queries.py
```

### Use in Your Code
```python
from rag_pipeline import SHLRAGPipeline

pipeline = SHLRAGPipeline()

# Get recommendations
results = pipeline.recommend(
    query="Java developer with communication skills",
    top_k=5,
    use_reranking=True
)

# Process results
for r in results:
    print(f"{r['name']} ({r['id']}) - URL: {r['url']}")
```

---

## 6. Expected Output

```
==============================================================
DATABASE VALIDATION
==============================================================
{
  "total_assessments": 518,
  "sample_size": 5,
  "missing_fields": {
    "name": 0,
    "url": 0,
    "type": 2,
    "domain": 1
  },
  "status": "✅ VALID"
}

==============================================================
TESTING RECOMMENDATIONS
==============================================================

📝 Processing query: Java developer with strong communication skills

Step 1: Retrieving similar assessments...
Retrieved 20 candidates

🔍 Initial Retrieval (Top 5):
  1. Java Programming Test (Score: 0.8234) - Type: K
  2. Communication Skills Assessment (Score: 0.7891) - Type: P
  3. Software Development Fundamentals (Score: 0.7654) - Type: K
  4. Teamwork & Collaboration (Score: 0.7432) - Type: P
  5. Problem Solving Assessment (Score: 0.7123) - Type: K

Step 2: Reranking with Amazon Nova...

✅ Final Recommendations (5 results):

  1. Java Programming Test
     ID: SHL_0042
     Type: K | Domain: Software Development
     URL: https://www.shl.com/...
     Similarity: 0.8234
     Reason: Directly relevant to Java developer technical skills

  2. Communication Skills Assessment
     ID: SHL_0087
     Type: P | Domain: Behavioral
     URL: https://www.shl.com/...
     Similarity: 0.7891
     Reason: Addresses the communication requirement mentioned in query

  ...
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `chromadb.errors.InvalidCollectionException` | Check collection name matches your setup |
| `botocore.exceptions.NoCredentialsError` | Verify AWS credentials in `.env` |
| Empty retrieval results | Validate embeddings were generated correctly |
| Reranking fails silently | Check Nova model ID and API access |
| Low similarity scores | Embeddings might not be computed; regenerate with Nova |

---

## Next Steps

1. ✅ Run `validate_db.py` to confirm DB quality
2. ✅ Run `rag_pipeline.py` with 2-3 test queries
3. ✅ Verify retrieval makes semantic sense
4. ✅ If reranking works, enable it
5. ✅ Load your 10 training queries and compute Mean Recall@10
6. 🚀 Optimize for domain balancing next
