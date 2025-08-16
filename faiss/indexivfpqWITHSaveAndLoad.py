import mysql.connector
import numpy as np 
from sentence_transformers import SentenceTransformer
import time
import faiss


conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password = "Root@123",
    database = "sample_db"
)

cursor = conn.cursor()

cursor.execute("Select * from sample_table")
rows = cursor.fetchall()


texts =  [] 
embeddings = []

for row in rows:
    vec = np.frombuffer(row[2],dtype='float32')
    embeddings.append(vec)
    texts.append(row[1])

print(texts)

embeddings = np.array(embeddings).astype('float32')

model = SentenceTransformer('all-MiniLM-L6-v2')

dimention = embeddings.shape[1]
quantizer = faiss.IndexFlatL2(dimention)

nlist = 1
m = 1
nbits = 2

index = faiss.IndexIVFPQ(quantizer,dimention,nlist,m,nbits)

index.nprobe = 1

index.train(embeddings)

index.add(embeddings)

query = "Teamwork is better than solowork"
query_vector = model.encode([query]).astype('float32')

faiss.write_index(index,"index_ivfpq.index")

Distances,Indices = index.search(query_vector,2)
for i,idx in enumerate(Indices[0]):
    print(texts[idx], f"Distances : {Distances[0][i]:.2f}")


index2 = faiss.read_index("index_ivfpq.index")

query = "Life is beautiful"
query_vector = model.encode([query]).astype('float32')

print("---------------------------------------------")

distances,indexes = index2.search(query_vector,3)
print(distances)
print(indexes)

conn.close()