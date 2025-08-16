import mysql
import mysql.connector
import time
from sentence_transformers import SentenceTransformer
import faiss


conn = mysql.connector.connect(
    host = "localhost",
    user = "root",
    password = "Root@123",
    database = "sample_db"
)

cursor = conn.cursor()

cursor.execute("select * from records")
row = cursor.fetchall()
texts = []

for r in row:
    texts.append(r[0])

model = SentenceTransformer("all-MiniLM-L6-V2")

embedding = model.encode(texts).astype('float32')

dimention = embedding.shape[1]

query = "How AI is booming?"
query_vector = model.encode([query]).astype('float32')

index_ifl = faiss.IndexFlatL2(dimention)
quantizer = faiss.IndexFlatL2(dimention)
index_ivf = faiss.IndexIVFFlat(quantizer,dimention,5)
index_hnsw = faiss.IndexHNSWFlat(dimention,32)

index_ifl.add(embedding)
index_ivf.train(embedding)
index_ivf.add(embedding)

start = time.time()
Distance_ifl,indices_ifl = index_ifl.search(query_vector,10)
for i,idx in enumerate(indices_ifl[0]):
    print(f"Top 3 Indices : {texts[idx]} (Distance : {Distance_ifl})")
print("Time Taken By  indexflatl2 is : ",round(time.time()-start,3))

print("-----------------------------------------------------")

start = time.time()
Distance_ivf,indices_ivf = index_ifl.search(query_vector,3)
for i,idx in enumerate(indices_ivf[0]):
    print(f"Top 3 Indices : {texts[idx]} (Distance : {Distance_ivf})")
print("Time Taken By  indexivfflat is : ",round(time.time()-start,3))

print("-----------------------------------------------------")

start = time.time()
Distance_hnsw,indices_hnsw = index_hnsw.search(query_vector,3)
for i,idx in enumerate(indices_hnsw[0]):
    print(f"Top 3 Indices : {texts[idx]} (Distance : {Distance_hnsw})")
print("Time Taken By  indexHNSWFlat is : ",round(time.time()-start,3))

print("-----------------------------------------------------")


conn.close()


















