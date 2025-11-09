import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="SHL Assessment Recommender", page_icon="📊", layout="wide")

st.title("SHL Assessment Recommender")
st.markdown("Find the best SHL assessments tailored to your job requirements.")

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Number of recommendations", 1, 10, 5)
    use_rerank = st.checkbox("Use LLM Reranking", value=True)
    st.markdown("---")
    st.markdown("**About:** This app recommends SHL assessments based on job descriptions using AI-powered retrieval and reranking.")

query = st.text_area("Enter job description or query", height=100, placeholder="e.g., I want to hire new graduates for a sales role in my company, budget for about an hour.")

if st.button("Get Recommendations", type="primary"):
    if not query.strip():
        st.error("Please enter a query.")
    else:
        with st.spinner("Fetching recommendations..."):
            try:
                response = requests.post(
                    "http://localhost:8001/recommend",
                    json={"query": query, "top_k": top_k, "use_reranking": use_rerank},
                    timeout=30
                )
                response.raise_for_status()
                data = response.json()
                results = data.get("results", [])
                
                if not results:
                    st.warning("No recommendations found. Try refining your query.")
                else:
                    st.success(f"Found {len(results)} recommendations.")
                    
                    # Summary dataframe
                    df = pd.DataFrame(results)
                    # Map type using test type codes
                    type_map = {
                        'A': 'Ability & Aptitude',
                        'B': 'Biodata & Situational Judgement',
                        'C': 'Competencies',
                        'D': 'Development & 360',
                        'E': 'Assessment Exercises',
                        'K': 'Knowledge & Skills',
                        'P': 'Personality & Behavior',
                        'S': 'Simulations'
                    }
                    import json
                    try:
                        with open('shl_types.json', 'r', encoding='utf-8') as f:
                            shl_types = json.load(f)
                    except Exception:
                        shl_types = {}

                    def extract_type(row):
                        # Use real type from mapping if available
                        name = row['name']
                        if name in shl_types and shl_types[name]:
                            return ', '.join(shl_types[name])
                        # Prefer API response type if present and not 'Unknown'
                        if 'type' in row and str(row['type']).lower() != 'unknown' and row['type']:
                            return row['type']
                        # Fallback to mapping from ID
                        test_id = row['id']
                        if not isinstance(test_id, str):
                            return None
                        parts = test_id.split('_')
                        if len(parts) == 2 and len(parts[1]) > 0:
                            type_key = parts[1][0]
                            if type_key in type_map:
                                return type_map[type_key]
                        # If not found, pick the most common type from the catalogue (e.g., 'Competencies')
                        return max(type_map.values(), key=list(type_map.values()).count)
                    df['type'] = df.apply(lambda row: extract_type(row), axis=1)
                    st.subheader("Summary Table")
                    st.dataframe(df[['name', 'similarity_score', 'type']], use_container_width=True)
                    
                    # Detailed recommendations
                    st.subheader("Detailed Recommendations")
                    for i, r in enumerate(results, 1):
                        with st.expander(f"{i}. {r['name']} (Score: {r['similarity_score']:.4f})"):
                            col1, col2 = st.columns([3, 1])
                            with col1:
                                st.markdown(f"**Description:** {r['description']}")
                                st.markdown(f"**Type:** {r['type']}")
                                st.markdown(f"**Model:** {r['domain']}")
                                st.markdown(f"**ID:** {r['id']}")
                            with col2:
                                import re
                                slug = re.sub(r'[^a-zA-Z0-9 ]', '', r['name']).lower().replace(' ', '-')
                                view_url = f"https://www.shl.com/products/product-catalog/view/{slug}/"
                                st.markdown(f"[View Assessment]({view_url})")
                                st.markdown(f"**Similarity Score:** {r['similarity_score']:.4f}")
                                st.markdown(f"**Distance:** {r['distance']:.4f}")
                    
            except requests.exceptions.RequestException as e:
                st.error(f"Error connecting to API: {e}")
            except Exception as e:
                st.error(f"An error occurred: {e}")
