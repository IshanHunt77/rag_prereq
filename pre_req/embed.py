from google import genai
from dotenv import load_dotenv
import os
import numpy as np
from vectordb import VectorDB

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

result = client.models.embed_content(
    model="gemini-embedding-001",
    contents="What is the meaning of life?"
)
result2 = client.models.embed_content(
    model="gemini-embedding-001",
    contents="Lion is strongest animal."
)
print(result.embeddings)
print(result2.embeddings)

a = np.array(result.embeddings[0].values)
b = np.array(result2.embeddings[0].values)

dot_product = np.dot(a, b)
magnitude_a = np.linalg.norm(a)
magnitude_b = np.linalg.norm(b)

cosine_similarity = dot_product / (magnitude_a * magnitude_b)

print(f"Similarity Score: {cosine_similarity}")



db = VectorDB()
db.add_doc("Lion is fastest animal.")
db.add_doc("The meaning of life is personal.")

print(db.search("lion is?", k=1))