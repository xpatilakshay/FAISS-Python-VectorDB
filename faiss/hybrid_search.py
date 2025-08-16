import mysql.connector
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Root@123",
    database="sample_db"
)

cursor = conn.cursor()

cursor.execute("select text_column,embedding,category from sample_table")
rows = cursor.fetchall()

filtered_texts = []
filtered_embeddings = []
filtered_category = "compound"

for text_column,embedding,category in rows:
    if category == filtered_category:
        vec = np.frombuffer(embedding,dtype='float32')
        filtered_embeddings.append(vec)
        filtered_texts.append(text_column)

if not filtered_embeddings:
    print("Embedding not found!....")

model = SentenceTransformer('all-MiniLM-L6-v2')

filtered_embeddings = np.array(filtered_embeddings).astype('float32')
dimention = filtered_embeddings.shape[1]
index = faiss.IndexFlatL2(dimention)

index.add(filtered_embeddings)

query = "Teamwork is better"
query_vector = model.encode([query]).astype('float32')
distance,indices = index.search(query_vector,3)

for i,idx in enumerate(indices[0]):
    print(filtered_texts[idx],"-----Distance : ",distance[0][i])

conn.close()