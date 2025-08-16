from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import mysql.connector


conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Root@123",
    database="sample_db"
)

cursor = conn.cursor()

ids = []
texts = []
vectors = []

cursor.execute("Select * from sample_table")
rows = cursor.fetchall()

for row in rows:
    vec = np.frombuffer(row[2],dtype='float32')
    vectors.append(vec)
    texts.append(row[1])
    ids.append(row[0])

vectors = np.array(vectors).astype('float32')
ids  = np.array(ids).astype('float32')

dimention = vectors.shape[1]

index_flat = faiss.IndexFlatL2(dimention)

index_idmap = faiss.IndexIDMap(index_flat)

index_idmap.add_with_ids(vectors,ids)

faiss.write_index(index_idmap,"index_idmap.index")
print("Index Saved successfully!....")

conn.close()