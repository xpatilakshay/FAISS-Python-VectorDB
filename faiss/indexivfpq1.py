import mysql.connector
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import time



conn = mysql.connector.connect(
    host = "localhost",
    user = "root",
    password = "Root@123",
    database = "sample_db"
)

cursor = conn.cursor()

cursor.execute("Select text_column from sample_table")
rows = cursor.fetchall()

texts = []

for i in rows:
    texts.append(i[0])


model  = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(texts).astype('float32')

dimention = embeddings.shape[1]

quantizer = faiss.IndexFlatL2(dimention)

nlist = 1 #nlist is number of clustures/groups
m = 1
nbits = 2

index = faiss.IndexIVFPQ(quantizer,dimention,nlist,m,nbits)

query = input("Enter you query : ")
query_vector = model.encode([query]).astype('float32')

index.train(embeddings)
index.add(embeddings)

index.nprobe = 1 #number of clusters search at query time
distance , indices = index.search(query_vector,2)


print("Indices are : \n",indices)
print("Distances : ",distance)

for i,indx in enumerate(indices[0]):
    print(texts[indx])

conn.close()

