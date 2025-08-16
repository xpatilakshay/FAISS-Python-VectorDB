import numpy as np 
import faiss
from sentence_transformers import SentenceTransformer


model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("index_idmap.index")

query = "Hello world"
query_vector = model.encode([query]).astype('float32')

distances,indices = index.search(query_vector,2)
print(distances)
print(indices)


#Removind Id

remove_id = np.array([20])
index.remove_ids(remove_id)

print(f"ID : {remove_id} removed succesfully!.....")

faiss.write_index(index,"index_idmap.index")
print("Index Updated succesfully..")

