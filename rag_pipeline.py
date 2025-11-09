import os
import json
import boto3
import chromadb
from typing import List, Dict, Optional
from dotenv import load_dotenv
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

class SHLRAGPipeline:
    """
    Basic RAG Pipeline for SHL Assessment Recommender
    - Retrieves from Chroma DB
    - Reranks with Amazon Nova LLM
    """

    def __init__(self, chroma_db_path: str = "./chroma_db"):
        """Initialize Chroma client and Bedrock LLM"""
        self.chroma_client = chromadb.PersistentClient(path=chroma_db_path)
        self.collection = self.chroma_client.get_collection(
            name="shl_assessments"
        )
        logger.info(f"✅ Chroma DB loaded. Total documents: {self.collection.count()}")
        self.bedrock = boto3.client(
            'bedrock-runtime',
            region_name=os.getenv('AWS_REGION', 'us-east-1')
        )
        logger.info("✅ AWS Bedrock initialized")

    def slugify(self, text: str) -> str:
        """Convert text to a URL-friendly slug."""
        text = text.lower()
        text = re.sub(r'[^\w\s-]', '', text)  # Remove special characters
        text = re.sub(r'[\s_-]+', '-', text)  # Replace spaces and underscores with hyphens
        text = text.strip('-')
        return text
    
    def retrieve(self, query: str, top_k: int = 10) -> List[Dict]:
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            assessments = []
            for doc, metadata, distance in zip(documents, metadatas, distances):
                similarity_score = 1 / (1 + distance)
                print(f"Metadata: {metadata}")  # Debug

                # Extract type from description
                assessment_type = metadata.get("type", "Unknown")
                if assessment_type == "Unknown":
                    # First, try parsing the description
                    if "|" in doc:
                        parts = doc.split("|")
                        if len(parts) >= 3:
                            potential_type = parts[2].strip()
                            if potential_type in ["Personality & Behavior", "Knowledge & Skills", "Cognitive", "Behavioral"]:
                                assessment_type = potential_type
                            elif potential_type == "ABP":
                                assessment_type = "Personality & Behavior"
                            elif potential_type == "ABKPS":
                                assessment_type = "Personality & Behavior"  # Assuming ABKPS is similar
                            elif potential_type == "Individual Test Solutions":
                                # Check the next part for more details
                                if len(parts) > 3:
                                    next_part = parts[3].strip()
                                    if "personality" in next_part.lower() or "behavior" in next_part.lower():
                                        assessment_type = "Personality & Behavior"
                                    elif "cognitive" in next_part.lower() or "aptitude" in next_part.lower():
                                        assessment_type = "Cognitive"
                                    elif "knowledge" in next_part.lower() or "skills" in next_part.lower():
                                        assessment_type = "Knowledge & Skills"
                                    else:
                                        assessment_type = "Knowledge & Skills"  # Default for Individual Test Solutions
                            elif potential_type == "Pre-packaged Job Solutions":
                                assessment_type = "Personality & Behavior"  # Based on the example
                            else:
                                assessment_type = "Unknown"
                    # If still unknown, check keywords in the entire description
                    if assessment_type == "Unknown":
                        desc_lower = doc.lower()
                        name_lower = metadata.get("name", "").lower()
                        combined_text = desc_lower + " " + name_lower
                        if any(word in combined_text for word in ["personality", "behavior", "leadership", "emotional", "interpersonal", "motivation", "values", "traits", "emotional intelligence", "teamwork", "communication", "conflict resolution"]):
                            assessment_type = "Personality & Behavior"
                        elif any(word in combined_text for word in ["cognitive", "aptitude", "numerical", "verbal", "logical", "reasoning", "problem solving", "analytical thinking", "decision making", "memory", "attention", "spatial", "abstract", "inductive", "deductive"]):
                            assessment_type = "Cognitive"
                        elif any(word in combined_text for word in ["knowledge", "skills", "technical", "programming", "data analysis", "accounting", "financial", "competency", "expertise", "proficiency", "certification", "job knowledge", "industry knowledge"]):
                            assessment_type = "Knowledge & Skills"
                        else:
                            assessment_type = "Cognitive"  # Default to Cognitive if unknown

                # Extract domain from name or description
                assessment_domain = metadata.get("domain", "Unknown")
                if assessment_domain == "Unknown":
                    name_lower = metadata.get("name", "").lower()
                    desc_lower = doc.lower()
                    combined_text = name_lower + " " + desc_lower
                    if any(keyword in combined_text for keyword in ["sales", "customer", "retail", "marketing", "business development", "account management", "negotiation", "persuasion"]):
                        assessment_domain = "Sales"
                    elif any(keyword in combined_text for keyword in ["java", "developer", "technical", "data", "analyst", "python", "sql", "programming", "software", "financial", "accounting", "engineering", "it", "cybersecurity", "database", "cloud", "ai", "machine learning", "analytics"]):
                        assessment_domain = "Technical"
                    elif any(keyword in combined_text for keyword in ["personality", "behavior", "leadership", "communication", "emotional", "interpersonal", "hr", "human resources", "talent", "teamwork", "motivation", "values", "traits", "emotional intelligence", "conflict resolution", "feedback", "coaching"]):
                        assessment_domain = "Behavioral"
                    elif any(keyword in combined_text for keyword in ["cognitive", "aptitude", "numerical", "verbal", "logical", "reasoning", "assessment", "test", "problem solving", "analytical thinking", "decision making", "memory", "attention", "spatial", "abstract", "inductive", "deductive"]):
                        assessment_domain = "Cognitive"
                    else:
                        assessment_domain = "General"

                name = metadata.get("name", "Unknown")
                slug = self.slugify(name)
                assessments.append({
                    "name": name,
                    "id": metadata.get("id", "Unknown"),
                    "description": doc,
                    "url": f"https://www.shl.com/products/product-catalog/view/{slug}/",
                    "type": assessment_type,
                    "domain": assessment_domain,
                    "similarity_score": round(similarity_score, 4),
                    "distance": round(distance, 4)
                })
            logger.info(f"✅ Retrieved {len(assessments)} assessments from Chroma")
            return assessments
        except Exception as e:
            logger.error(f"❌ Retrieval failed: {str(e)}")
            return []
    
    def rerank_with_nova(self, query: str, assessments: List[Dict], top_k: int = 5) -> List[Dict]:
        if not assessments:
            return []
        assessment_list = "\n".join([
            f"{i+1}. {a['name']} (ID: {a['id']}, Type: {a['type']})\n   Description: {a['description'][:100]}..."
            for i, a in enumerate(assessments[:10])
        ])
        prompt = f"""You are an expert in hiring assessments. Given the following query and list of assessments, rank them by relevance (most relevant first).

Query: {query}

Assessments:
{assessment_list}

Return ONLY a JSON array with the ranking order. Format:
[{{"id": "SHL_XXXX", "name": "Assessment Name", "rank": 1, "reason": "brief reason"}}]

Be strict about relevance. Only return the most relevant assessments."""
        try:
            response = self.bedrock.invoke_model(
                modelId="amazon.nova-pro-v1:0",
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "messages": [
                        {
                            "role": "user",
                            "content": [prompt]
                        }
                    ]
                })
            )
            response_body = json.loads(response.get("body").read())
            assistant_message = response_body.get("content", [{}])[0].get("text", "")
            import re
            json_match = re.search(r'\[.*\]', assistant_message, re.DOTALL)
            if json_match:
                ranked_data = json.loads(json_match.group())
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
        return sorted(assessments, key=lambda x: x["similarity_score"], reverse=True)[:top_k]
    
    def recommend(self, query: str, top_k: int = 5, use_reranking: bool = True) -> List[Dict]:
        logger.info(f"\n📝 Processing query: {query}\n")
        logger.info("Step 1: Retrieving similar assessments...")
        retrieved = self.retrieve(query, top_k=20)
        if not retrieved:
            logger.error("No assessments retrieved!")
            return []
        logger.info(f"Retrieved {len(retrieved)} candidates")
        print("\n🔍 Initial Retrieval (Top 5):")
        for i, a in enumerate(retrieved[:5], 1):
            print(f"  {i}. {a['name']} (Score: {a['similarity_score']}) - Type: {a['type']}")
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
        try:
            logger.info("\n🔍 Validating Chroma DB...\n")
            count = self.collection.count()
            sample = self.collection.get(limit=5, include=["documents", "metadatas"])
            logger.info(f"✅ Total assessments: {count}")
            logger.info(f"✅ Sample metadata keys: {list(sample['metadatas'][0].keys()) if sample['metadatas'] else 'None'}")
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
    pipeline = SHLRAGPipeline(chroma_db_path="./chroma_db")
    print("\n" + "="*60)
    print("DATABASE VALIDATION")
    print("="*60)
    validation_report = pipeline.validate_db()
    print(json.dumps(validation_report, indent=2))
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
    for query in test_queries[:2]:
        print("\n" + "="*60)
        recommendations = pipeline.recommend(
            query=query,
            top_k=5,
            use_reranking=True
        )
        print("="*60)

if __name__ == "__main__":
    main()
