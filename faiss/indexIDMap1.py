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

IDs = [i+10 for i in range(len(texts))]

model  = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(texts).astype('float32')

dimention = embeddings.shape[1]

index_indexflatl2 = faiss.IndexFlatL2(dimention)

index_indexidmap = faiss.IndexIDMap(index_indexflatl2)

index_indexidmap.add_with_ids(embeddings,np.array(IDs))

query = input("Enter you query : ")
query_vector = model.encode([query]).astype('float32')

distance , returned_ids = index_indexidmap.search(query_vector,2)

print("Returned Ids are : \n",returned_ids)
print("Distances : ",distance)

for i,indx in enumerate(returned_ids[0]):
    print(texts[i])

conn.close()

