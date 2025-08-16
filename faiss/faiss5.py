# import numpy as np
# import faiss
# from sentence_transformers import SentenceTransformer


# no_of_vectors = 5
# dimentions = 4

# vectors = np.random.rand(no_of_vectors,dimentions)

# index = faiss.IndexFlatL2(dimentions)

# index.add(vectors)


# query_vector = np.random.rand(1,dimentions)
# print(query_vector)


# distance,indices = index.search(query_vector,2)
# print(distance)
# print(indices)


# print(vectors)














# import faiss
# from sentence_transformers import SentenceTransformer
# import numpy as np




# texts = [
#     'Power of AI',
#     'Stongest man on earth',
#     'Tesla is a self driving car',
#     'Tata motors jus have launched harrier ev'
# ]

# model = SentenceTransformer('all-MiniLM-L6-v2')

# embeddings = model.encode(texts).astype('float32')
# print("Embedding are as follows for all texts \n",embeddings)

# dimention = embeddings.shape[1]

# index = faiss.IndexFlatL2(dimention)
# quantizer = faiss.IndexFlatL2(dimention)
# index1 = faiss.IndexIVFFlat(quantizer,dimention,3)
# index2 = faiss.IndexHNSWFlat(dimention,32)


# index.add(embeddings)
# index1.train(embeddings)
# index1.add(embeddings)
# index2.add(embeddings)

# query = "Cars are intelligent nowdays"
# query_vector = model.encode([query]).astype('float32')

# distance,indices = index.search(query_vector,3)
# print(distance)
# print(indices)

# for i in indices[0]:
#     print(texts[i])









#fetching data form database

import mysql.connector
import faiss
import numpy as np 
from sentence_transformers import SentenceTransformer
import time


conn = mysql.connector.connect(
    host="localhost",
    username = "root",
    password = "Root@123",
    database = "sample_db"
)


cursor = conn.cursor()

cursor.execute("select * from sample_table")
row  = cursor.fetchall()
texts = [] 
ids = []

for i in row:
    ids.append(i[0])
    texts.append(i[1])

print("Texts We have are as follows : \n",texts)

model = SentenceTransformer('all-MiniLM-L6-v2')

embeddings = model.encode(texts).astype('float32')
print("Embeddings for the Text are as follows : \n",embeddings)

for i in range(len(embeddings)):
    vectors = embeddings[i].tobytes()
    update_query = "update sample_table set embedding = %s where id = %s"
    cursor.execute(update_query,(vectors,ids[i]))

conn.commit()

dimention = embeddings.shape[1]

index = faiss.IndexFlatL2(dimention)

index.add(embeddings)

query = "Ai tools are harmful for developers who doesnt use them"
query_vector = model.encode([query]).astype('float32')

start = time.time()
distance,indices = index.search(query_vector,2)
print("Time Taken to search :",time.time()-start)

print(f"Closest Matches for Query : \"{query}\" are as follows : \n")
for i,idx in enumerate(indices[0]):
    print(texts[i],f"(Distances {distance[0][i]:.2f})")

conn.close()
