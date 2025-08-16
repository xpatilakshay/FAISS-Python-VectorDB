from sentence_transformers import SentenceTransformer
import numpy
from sklearn.metrics.pairwise import cosine_distances


model = SentenceTransformer('all-MiniLM-L6-V2')

text = [
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
    "I love machine learning."
]


embedding  = model.encode(text)

similarity_matrix = cosine_distances(embedding)

print(similarity_matrix)