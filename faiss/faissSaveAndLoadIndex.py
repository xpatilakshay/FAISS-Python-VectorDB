import faiss
import mysql.connector
import numpy
import time 
from sentence_transformers import SentenceTransformer


conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Root@123",
    database="sample_db"
)

cursor = conn.cursor()

query = cursor.execute("select * from records2")
rows = cursor.fetchall()

texts = []
ids = []

for row in rows:
    ids.append(row[0])
    texts.append(row[1])

model = SentenceTransformer("all-MiniLM-L6-V2")
embedding = model.encode(texts)

Dimention = embedding.shape[1]

index = faiss.IndexFlatL2(Dimention)
index.add(embedding)

faiss.write_index(index,"my_saved_index.index")
print("Index Created Successfully")


conn.close()




