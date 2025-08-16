import faiss
import mysql.connector
from sentence_transformers import SentenceTransformer
import time 
import numpy as np



model = SentenceTransformer('all-MiniLM-L6-v2')

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Root@123",
    database="sample_db"
)

cursor = conn.cursor()

cursor.execute("select embedding from records2")
rows = cursor.fetchall()

vectors = []

for row in rows:
    vec = np.frombuffer(row[0],dtype='float32')
    vectors.append(vec)

# print(vectors) 


query = "Hello Welcome to world of cars"
query_vector = model.encode([query])


index = faiss.read_index("my_saved_index.index")

distance,indices = index.search(query_vector,3)

print(distance)
print(indices)

conn.close()
