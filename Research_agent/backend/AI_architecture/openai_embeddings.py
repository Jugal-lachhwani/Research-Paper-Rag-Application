import numpy as np
from openai import OpenAI


class OpenAIEmbedder:
    """Drop-in replacement for the SentenceTransformer API used in this app
    (``encode`` and ``similarity``), backed by the OpenAI embeddings endpoint."""

    BATCH_SIZE = 256

    def __init__(self, model: str, dimensions: int):
        self.model = model
        self.dimensions = dimensions
        self.client = OpenAI()

    def encode(self, texts):
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        vectors = []
        for i in range(0, len(items), self.BATCH_SIZE):
            batch = items[i : i + self.BATCH_SIZE]
            resp = self.client.embeddings.create(
                model=self.model, input=batch, dimensions=self.dimensions
            )
            vectors.extend(d.embedding for d in resp.data)
        arr = np.asarray(vectors, dtype=np.float32)
        return arr[0] if single else arr

    @staticmethod
    def similarity(a, b):
        a = np.atleast_2d(a)
        b = np.atleast_2d(b)
        a = a / np.linalg.norm(a, axis=1, keepdims=True)
        b = b / np.linalg.norm(b, axis=1, keepdims=True)
        return a @ b.T
