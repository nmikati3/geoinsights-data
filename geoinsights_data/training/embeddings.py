import os

import numpy as np
from mistralai.client import Mistral

EMBEDDING_MODEL = "mistral-embed"
EMBEDDING_DIM = 1024

CLIENT = Mistral(api_key=os.environ.get("MISTRAL_API_KEY"))


def embed_texts(texts, batch_size=256):

    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    texts = list(texts)

    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)

    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("All inputs must be non-empty strings")

    # Deduplicate to reduce API costs
    unique = list(dict.fromkeys(texts))
    embeddings = {}

    for start in range(0, len(unique), batch_size):

        batch = unique[start:start + batch_size]

        response = CLIENT.embeddings.create(
            model=EMBEDDING_MODEL,
            inputs=batch
        )

        for item in response.data:
            embeddings[batch[item.index]] = item.embedding

    # Restore original order, including duplicates
    return np.array(
        [embeddings[text] for text in texts],
        dtype=np.float32
    )
