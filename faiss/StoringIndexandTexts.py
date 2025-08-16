import pickle
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np
import mysql.connector


conn = mysql.connector.connect(
    host = "localhost",
    user = "root",
    password = "Root@123",
    database = "sample_db"
)
cursor = conn.cursor()

cursor.execute("select * from sample_table")
rows = cursor.fetchall()

texts = []
embeddings = []

for row in rows:
    texts.append(row[1])
    vec = np.frombuffer(row[2],dtype='float32')
    embeddings.append(vec)

embeddings = np.array(embeddings).astype('float32')
dimentions = embeddings.shape[1]
nlist = 1
m = 1
nbits=2
nprobes = 1


with open("texts_pickle.pkl","wb") as f:
    pickle.dump(texts,f)
print("texts Succesfully saved")


model = SentenceTransformer('all-MiniLM-L6-v2')
quantizer = faiss.IndexFlatL2(dimentions)
index = faiss.IndexIVFPQ(quantizer,dimentions,nlist,m,nbits)

index.train(embeddings)
index.add(embeddings)


faiss.write_index(index,"indexivfpq.index")

query_string = "Hello welcome to Artificial intelligence zone"
query_vector = model.encode(['query_string'])

distances,Indices = index.search(query_vector,2)

print(distances)
print(Indices)


for i,idx in enumerate(Indices[0]):
    print(f"{texts[idx]}........(Distance : {distances[0][i]:.2f})") 

conn.close()