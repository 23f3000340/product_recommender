from fastapi import FastAPI, Request
from pydantic import BaseModel
from rag_pipeline import SHLRAGPipeline
import uvicorn
import os

app = FastAPI()

# Initialize pipeline (reuse your existing ChromaDB and Nova LLM setup)
pipeline = SHLRAGPipeline(chroma_db_path=os.getenv("CHROMA_DB_PATH", "./chroma_db"))

class RecommendRequest(BaseModel):
    query: str
    top_k: int = 5
    use_reranking: bool = True

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/recommend")
def recommend(request: RecommendRequest):
    results = pipeline.recommend(
        query=request.query,
        top_k=request.top_k,
        use_reranking=request.use_reranking
    )
    return {"query": request.query, "results": results}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
