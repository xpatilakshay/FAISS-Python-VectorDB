from sentence_transformers import SentenceTransformer
import faiss


load_index = faiss.read_index("my_saved_index.index")
print("Index loaded succesfully")

model  = SentenceTransformer('all-MiniLM-L6-v2')

query = "AI tools are designed by AI Enginners"
query_vector = model.encode([query]).astype('float32')

distance,indices = load_index.search(query_vector,3)

print("Distances : ",distance)
print("Indices : ",indices)


