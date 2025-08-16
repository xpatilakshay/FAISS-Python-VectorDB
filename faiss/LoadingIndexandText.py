import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

texts = []

with open("texts_pickle.pkl","rb") as f:
    texts = pickle.load(f)

print(texts)

model = SentenceTransformer("all-MiniLM-L6-v2")

load_index = faiss.read_index("indexivfpq.index")

query_vector = model.encode(["Hello World"]).astype('float32')

dist,indices = load_index.search(query_vector,2)

for i,idx in enumerate(indices[0]):
    print(texts[idx],"------Distance : ",dist[0][i])
print("is Index Trained?..",load_index.is_trained)
