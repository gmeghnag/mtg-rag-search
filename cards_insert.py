import httpx
import logging
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_scryfall_cards():
    r = httpx.get("https://api.scryfall.com/bulk-data")
    out = r.json()
    oracle_cards_download_uri = [i for i in out["data"] if i.get("name") == "Oracle Cards"][0]["download_uri"]
    r = httpx.get(oracle_cards_download_uri)
    oracle_cards = r.json()
    cards = [
        {"name": card.get("name"),
         "image": card.get("image_uris", {}).get("border_crop", ""),
         "mana_cost": card.get("mana_cost"),
         "cmc": card.get("cmc"),
         "type_line": card.get("type_line"),
         "text": card.get("oracle_text"),
         "colors": card.get("colors"),
         "color_identity": card.get("color_identity"),
         "gatherer": card.get("related_uris", {}).get("gatherer")
         } 
        for card in oracle_cards if card.get("layout", "") == "normal"]
    return cards


def create_qdrant_collection(qdrant_client,collection_name,vector_size=1024,recreate=False):
    if recreate and qdrant_client.collection_exists(collection_name):
        qdrant_client.delete_collection(collection_name)
        logger.info(f"Deleted existing collection: {collection_name}")
        
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.DOT
            )
        )
        logger.info(f"Created collection '{collection_name}' with DOT product similarity")
    else:
        logger.info(f"Collection '{collection_name}' already exists")


def embed_documents(model,documents,batch_size=32,show_progress=True):
    texts = [doc["text"] for doc in documents]
    
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True
    )
    
    return embeddings.tolist()


def upsert_batch(qdrant_client,collection_name,documents, embeddings):
    points = []
    for doc, embedding in zip(documents, embeddings):
        point_id = str(uuid.uuid4())
        
        payload = {
            "cmc": doc.get("cmc"),
            "color_identity": doc.get("color_identity"),
            "colors": doc.get("colors"),
            "gatherer": doc.get("gatherer"),
            "image": doc.get("image"),
            "mana_cost": doc.get("mana_cost"),
            "name": doc.get("name"),
            "text": doc.get("text"),
            "type_line": doc.get("type_line")
        }
        
        points.append(
            PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload
            )
        )

    qdrant_client.upsert(collection_name=collection_name,points=points,wait=True)


def process_and_store_documents(
    documents,
    model_name="mixedbread-ai/mxbai-embed-large-v1",
    collection_name="collection_v1",
    qdrant_host="localhost",
    qdrant_port=6333,
    vector_size=1024,
    embedding_batch_size=32,
    upsert_batch_size=100,
    recreate_collection=False
):
    logger.info(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)
    
    qdrant_client = QdrantClient(host=qdrant_host, port=qdrant_port)
    
    create_qdrant_collection(
        qdrant_client=qdrant_client,
        collection_name=collection_name,
        vector_size=vector_size,
        recreate=recreate_collection
    )
    
    total_docs = len(documents)
    logger.info(f"Processing {total_docs} documents in batches of {upsert_batch_size}...")
    
    processed_count = 0
    
    for i in range(0, total_docs, upsert_batch_size):
        batch_docs = documents[i:i + upsert_batch_size]
        
        logger.info(f"Embedding batch {i // upsert_batch_size + 1} ({len(batch_docs)} documents)...")
        batch_embeddings = embed_documents(
            model=model,
            documents=batch_docs,
            batch_size=embedding_batch_size,
            show_progress=False
        )
        
        logger.info(f"Upserting batch {i // upsert_batch_size + 1}...")
        upsert_batch(
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            documents=batch_docs,
            embeddings=batch_embeddings
        )
        
        processed_count += len(batch_docs)
        logger.info(f"Progress: {processed_count}/{total_docs} documents processed")

    
    logger.info(f"Pipeline complete: {processed_count} documents processed and stored")
    return processed_count


def main():
    cards = get_scryfall_cards()
    
    count = process_and_store_documents(
        documents=cards,
        model_name="mixedbread-ai/mxbai-embed-large-v1",
        collection_name="mtg",
        qdrant_host="localhost",
        qdrant_port=6333,
        vector_size=1024,
        embedding_batch_size=32,
        upsert_batch_size=100,
        recreate_collection=False
    )
    
    print(f"\n✓ Successfully processed {count} documents\n")


if __name__ == "__main__":
    main()