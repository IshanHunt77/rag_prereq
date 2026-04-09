import math
from google import genai


class VectorDB:
	def __init__(self, model: str = "gemini-embedding-001"):
		self._model = model
		self._client = genai.Client()
		self._docs = []
		self._vectors = []

	def _embed(self, text: str):
		result = self._client.models.embed_content(
			model=self._model,
			contents=text,
		)
		return result.embeddings[0].values

	def _cosine(self, a, b):
		dot = sum(x * y for x, y in zip(a, b))
		mag_a = math.sqrt(sum(x * x for x in a))
		mag_b = math.sqrt(sum(y * y for y in b))
		if mag_a == 0.0 or mag_b == 0.0:
			return 0.0
		return dot / (mag_a * mag_b)

	def add_doc(self, text: str):
		vector = self._embed(text)
		self._docs.append(text)
		self._vectors.append(vector)

	def search(self, query: str, k: int = 3):
		query_vec = self._embed(query)
		scored = []
		for idx, doc_vec in enumerate(self._vectors):
			score = self._cosine(query_vec, doc_vec)
			scored.append((score, self._docs[idx]))
		scored.sort(key=lambda item: item[0], reverse=True)
		return scored[:k]
