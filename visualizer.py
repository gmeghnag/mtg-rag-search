import streamlit as st
import plotly.graph_objects as go
import numpy as np
import umap
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient

st.set_page_config(page_title="MTG RAG Visualizer", layout="wide")

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "mtg"
TOP_K_DEFAULT = 200

@st.cache_resource
def get_qdrant_client():
    return QdrantClient(url=QDRANT_URL)

@st.cache_resource
def get_embedding_model():
    return SentenceTransformer("mixedbread-ai/mxbai-embed-large-v1")

@st.cache_resource
def get_reranker_model():
    return CrossEncoder("mixedbread-ai/mxbai-rerank-large-v1")

def embed(text):
    model = get_embedding_model()
    return model.encode(text, normalize_embeddings=True, convert_to_numpy=True)

def rerank_results(query, texts, top_k=None):
    if not texts:
        return np.array([]), np.array([])
    
    reranker = get_reranker_model()
    pairs = [[query, text] for text in texts]
    scores = reranker.predict(pairs)
    ranked_indices = np.argsort(scores)[::-1]
    
    if top_k and top_k < len(ranked_indices):
        ranked_indices = ranked_indices[:top_k]
    
    return ranked_indices, scores[ranked_indices]

st.title("🧙‍♂️🔍 Magic The Gathering RAG Visualizer")

col1, col2 = st.columns([3, 1])
with col1:
    query_text = st.text_input("Enter your query", "")
with col2:
    use_reranking = st.checkbox("Enable Reranking", value=False)

col3, col4 = st.columns(2)
with col3:
    top_k = st.slider("Top K results to retrieve", 10, 500, TOP_K_DEFAULT)
with col4:
    if use_reranking:
        rerank_top_k = st.slider("Top K after reranking", 10, top_k, min(50, top_k))
    else:
        rerank_top_k = top_k

if query_text:
    with st.spinner(f"Processing... {'(with reranking)' if use_reranking else ''}"):
        query_embedding = embed(query_text)
        
        client = get_qdrant_client()
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding.tolist(),
            limit=top_k,
            with_vectors=True
        )

        if not results.points:
            st.warning("No results found")
            st.stop()

        points = list(results.points)
        payloads = [p.payload for p in points]
        texts = [p.get("text", "") for p in payloads]
        embeddings = np.array([p.vector for p in points])

        display_texts = texts[:rerank_top_k]
        display_embeddings = embeddings[:rerank_top_k]
        display_payloads = payloads[:rerank_top_k]
        display_points = points[:rerank_top_k]
        
        if use_reranking:
            with st.spinner("Reranking results..."):
                ranked_indices, rerank_scores = rerank_results(query_text, texts, rerank_top_k)
                
                if len(ranked_indices) > 0:
                    display_texts = [texts[i] for i in ranked_indices]
                    display_embeddings = embeddings[ranked_indices]
                    display_payloads = [payloads[i] for i in ranked_indices]
                    display_points = [points[i] for i in ranked_indices]
                    
                    for i, point in enumerate(display_points):
                        point.score = float(rerank_scores[i])
    
        all_embeddings = np.vstack([query_embedding.reshape(1, -1), display_embeddings])

        with st.spinner("Computing UMAP projection..."):
            n_neighbors = min(15, len(all_embeddings) - 1)
            reducer = umap.UMAP(n_components=3, metric="cosine", random_state=42, n_neighbors=n_neighbors)
            embedding_3d = reducer.fit_transform(all_embeddings)

        query_3d = embedding_3d[0:1]
        results_3d = embedding_3d[1:]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter3d(
            x=query_3d[:, 0], y=query_3d[:, 1], z=query_3d[:, 2],
            mode='markers', name='Query',
            marker=dict(size=10, color='red', line=dict(width=0.5, color='white')),
            hovertemplate='<b>QUERY</b><br>%{customdata[0]}<extra></extra>',
            customdata=[[query_text[:200]]]
        ))
        
        result_customdata = [
            [text[:200], payload.get("name", "N/A"), payload.get("image", "")] 
            for text, payload in zip(display_texts, display_payloads)
        ]
        
        result_sizes = [10 if i == 0 else 5 for i in range(len(results_3d))]
        
        fig.add_trace(go.Scatter3d(
            x=results_3d[:, 0], y=results_3d[:, 1], z=results_3d[:, 2],
            mode='markers', name='Results',
            marker=dict(size=result_sizes, color='blue', line=dict(width=0.5, color='white')),
            hovertemplate='<b>%{customdata[1]}</b><br>%{customdata[0]}<br><a href="%{customdata[2]}" target="_blank">View Image</a><extra></extra>',
            customdata=result_customdata
        ))
        
        fig.update_layout(
            margin=dict(l=0, r=0, b=0, t=0),
            scene=dict(xaxis_title="UMAP 1", yaxis_title="UMAP 2", zaxis_title="UMAP 3"),
            scene_camera=dict(eye=dict(x=2, y=2, z=2))
        )

        st.plotly_chart(fig, use_container_width=True)
        
        if use_reranking:
            st.info(f"📊 Retrieved {top_k} results, reranked to top {len(display_points)}")
        else:
            st.info(f"📊 Retrieved {len(display_points)} results")
        
        st.subheader("Top Results")
        for i, (point, text, payload) in enumerate(zip(display_points[:10], display_texts[:10], display_payloads[:10]), 1):
            score_label = "Rerank Score" if use_reranking else "Vector Score"
            with st.expander(f"{i}. {score_label}: {point.score:.4f} **{payload.get('name', 'N/A')}** - {text[:100]}..."):
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    image_url = payload.get('image', '')
                    if image_url:
                        st.image(image_url, width=200)
                    else:
                        st.info("No image available")
                
                with col2:
                    st.write(f"**Name:** {payload.get('name', 'N/A')}")
                    st.write(f"**Type:** {payload.get('type_line', 'N/A')}")
                    st.write(f"**CMC:** {payload.get('cmc', 'N/A')}")
                    st.write(f"**Text:** {text}")