# import faiss
# import numpy as np

# dimentions = 4
# no_of_vectors = 10

# vectors = np.random.rand(no_of_vectors,dimentions).astype('float32')

# index = faiss.IndexFlatL2(dimentions)

# index.add(vectors)

# query_vector = np.random.rand(1,dimentions).astype('float32')

# D,I = index.search(query_vector,5)

# print("Query vector\n",query_vector)
# print('\n All indexed vector',vectors)
# print("Top 5 Nearest Indices",I)
# print("Top 5 nearest distances",D)







# import faiss
# import numpy as np


# dimentions = 5
# no_of_vectors = 20

# vectors = np.random.rand(no_of_vectors,dimentions).astype('float32')

# index = faiss.IndexFlatL2(dimentions)
# index.add(vectors)


# query_vector = np.random.rand(1,dimentions).astype('float32')

# D,I = index.search(query_vector,3)

# print("Query Vector : ",query_vector)
# print("All Index vectors ",vectors)
# print("Top 5 Distance ",D)
# print("Top 5 Nearest indices ",I)












# import faiss #(stands for facebook ai similarity search)
# import numpy as np
# import time

# dimention = 128
# no_of_vectors = 1000

# vectors = np.random.rand(no_of_vectors,dimention).astype('float32')
# index = faiss.IndexFlatL2(dimention)
# quantizer = faiss.IndexFlatL2(dimention)
# index1 = faiss.IndexIVFFlat(quantizer,dimention,5)
# index2 = faiss.IndexHNSWFlat(dimention,32)

# index1.train(vectors)
# index.add(vectors)
# index1.add(vectors)
# index2.add(vectors)

# query_vector = np.random.rand(1,dimention).astype('float32')


# start = time.time()
# Distance,Indices = index.search(query_vector,5)
# print("Time : ",time.time()-start)

# start = time.time()
# Distance1,Indices1 = index1.search(query_vector,5)
# print("Time : ",time.time()-start)


# start = time.time()
# Distance2,Indices2 = index2.search(query_vector,5)
# print("Time : ",time.time()-start)


# print("Query Vector : ",query_vector)
# print("5 Nearest Distances : ",Distance)
# print("5 Nearsest Indices at ",Indices)
# print("All Vectors ",vectors)
# print("Time ",time.time())








# import faiss
# import numpy as np
# import time
# from sentence_transformers import SentenceTransformer


# texts = [
#     "What is a vector database?",
#     "How does FAISS work?",
#     "Paris is the capital of France.",
#     "Python is a popular programming language.",
#     "Tell me about deep learning and AI.",
#     "Machine learning is a subset of AI.",
#     "Cats are cute pets.",
#     "Dogs are loyal animals.",
#     "New York is a busy city.",
#     "SpaceX launches rockets into space."
# ]


# model = SentenceTransformer("all-MiniLM-L6-V2")

# embedding = model.encode(texts).astype('float32')

# dimention = embedding.shape[1]

# query = "What is artificial intelligence?"
# query_vector = model.encode([query]).astype('float32')

# index_ifl = faiss.IndexFlatL2(dimention)
# quantizer = faiss.IndexFlatL2(dimention)
# index_ivf = faiss.IndexIVFFlat(quantizer,dimention,5)
# index_hnsw = faiss.IndexHNSWFlat(dimention,32)

# index_ifl.add(embedding)
# index_ivf.train(embedding)
# index_ivf.add(embedding)
# index_hnsw.add(embedding)

# start = time.time()
# Distance_ifl,indices_ifl = index_ifl.search(query_vector,3)
# print("Time Taken By  indexflatl2 is : ",time.time()-start)


# start = time.time()
# Distance_ivf,indices_ivf = index_ifl.search(query_vector,3)
# print("Time Taken By  indexivfflat is : ",time.time()-start)


# start = time.time()
# Distance_ivf,indices_ivf = index_ifl.search(query_vector,3)
# print("Time Taken By  indexHNSWFlat is : ",time.time()-start)



