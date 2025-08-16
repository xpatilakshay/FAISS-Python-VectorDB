import faiss
from sentence_transformers import SentenceTransformer
import mysql.connector
import time

conn = mysql.connector.connect(
    host = "localhost",
    user="root",
    password="Root@123",
    database="sample_db"
)

cursor = conn.cursor()

texts = []
id = []

cursor.execute("select * from records")
query = cursor.fetchall()

for i in query:
    texts.append(i[1])
    id.append(i[0])


model = SentenceTransformer('all-MiniLM-L6-V2')
embeddings = model.encode(texts).astype('float32')

for i in range(len(texts)):
    vectors = embeddings[i].tobytes()
    q = "update records set embedding = %s where id = %s"
    cursor.execute(q,(vectors,id[i]))

conn.commit()
print("Embeddings inserted successfully!....")

dimentions = embeddings.shape[1]

query = "What is artificial intelligence"
query_vector = model.encode([query]).astype('float32')


index = faiss.IndexFlatL2(dimentions)

index.add(embeddings)

 
n = int(input("Enter the number that much closest sentenses you want "))

start = time.time()
distance,indices = index.search(query_vector,n)
print("Time taken : ",round(start-time.time(),3))

print("All Vectors : \n",texts)
# print("Their Embedding or vectors : ",embeddings)
print(indices)

# uq = "update records set text_column = %s where id = %s"
# cursor.execute(uq,("How are you",50))


for  i,idx in enumerate(indices[0]):
    print(f"Top {i+1} Indices : ",texts[idx]," Distance : ",distance[0][i])

conn.close()
