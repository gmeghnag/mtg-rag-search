> Not mantained, testing purpouse only.
# MTG RAG Visualizer
- Spin-up `Qdrant` database:
  ```
  podman run -d --rm -p 6333:6333 qdrant/qdrant
  ```
- Create python virtual env and install dependencies: 
  ```
  uv venv .venv
  source .venv/bin/activate
  uv pip install -r requirements.txt
  ```
- Create embeddings and insert into `Qdrant`:
  ```
  python3 cards_insert.py
  ```
- Query and visualize the search results:
  ```
  streamlit run visualizer.py --server.address=0.0.0.0
  ```