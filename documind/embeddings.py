import hashlib, math, re
STOP = set("the a an and or of to in is are was were for on with as by at from this that it be".split())
def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

class HashingEmbeddings:
    """Deterministic local embeddings (no API key): hashed bag-of-words, L2-normalised.
    Swap this class for OpenAI/LangChain embeddings without changing the rest."""
    def __init__(self, dim=512): self.dim = dim
    def embed(self, text):
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v*v for v in vec)) or 1.0
        return [v / norm for v in vec]
    def embed_documents(self, texts): return [self.embed(t) for t in texts]
    def embed_query(self, text): return self.embed(text)

def cosine(a, b):
    return sum(x*y for x, y in zip(a, b))
