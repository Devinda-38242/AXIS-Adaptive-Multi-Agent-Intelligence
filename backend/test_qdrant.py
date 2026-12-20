
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.services.vector_store import get_qdrant_client


def test_qdrant_connection():
    client: QdrantClient = get_qdrant_client()

    try:
        collection_name = "axis_connection_test"

        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=3,
                    distance=Distance.COSINE,
                ),
            )

        client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=1,
                    vector=[0.1, 0.2, 0.3],
                    payload={
                        "project": "AXIS",
                        "test": "connection",
                    },
                )
            ],
        )

        result = client.retrieve(
            collection_name=collection_name,
            ids=[1],
            with_payload=True,
        )

        if result:
            print("AXIS Qdrant connection successful!")
            print("Collection:", collection_name)
            print("Retrieved payload:", result[0].payload)
        else:
            print("Qdrant test failed.")

    finally:
        client.close()
        get_qdrant_client.cache_clear()


if __name__ == "__main__":
    test_qdrant_connection()
