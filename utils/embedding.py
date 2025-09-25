from sentence_transformers import SentenceTransformer

def chunk_text(text: str, max_tokens: int = 200, stride: int = 50):
    """
    Split text into overlapping chunks to preserve context.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == len(words):
            break
        start += (max_tokens - stride)
    return chunks

class Embedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, list_of_texts):
        # returns embeddings (list or np array)
        return self.model.encode(list_of_texts, normalize_embeddings=True)
