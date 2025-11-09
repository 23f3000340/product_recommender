import requests
import pandas as pd
import json

# Load the test queries from the Excel file
df = pd.read_excel('Gen_AI Dataset.xlsx')
test_queries = df['Query'].unique()

# Assuming the first query is labeled, use the last 9 as unlabeled test set
unlabeled_queries = test_queries[1:]  # Last 9 queries

print(f"Generating predictions for {len(unlabeled_queries)} unlabeled queries...")

predictions = []

for query in unlabeled_queries:
    try:
        response = requests.post(
            "http://localhost:8001/recommend",
            json={"query": query, "top_k": 10, "use_reranking": False}
        )
        if response.status_code == 200:
            results = response.json()["results"]
            for result in results:
                predictions.append({
                    "Query": query,
                    "Assessment_url": result.get("url", "")
                })
        else:
            print(f"Error for query: {query[:50]}... Status: {response.status_code}")
    except Exception as e:
        print(f"Exception for query: {query[:50]}...: {e}")

# Create DataFrame and save to CSV
pred_df = pd.DataFrame(predictions)
pred_df.to_csv('predictions.csv', index=False)

print("Predictions saved to predictions.csv")
print(f"Total predictions: {len(predictions)}")
