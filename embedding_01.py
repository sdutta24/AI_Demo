from sentence_transformers import SentenceTransformer
model = "all-MiniLM-L6-v2" #Declare a model name
embedder = SentenceTransformer(model) #Download the model and create an object of the model
word = "dog"
embedding = embedder.encode(word)
print(f"Embedding for the word '{word}' :\n{embedding}")
print(len(embedding))
print(embedding.shape)
sentence = "The dog is playing in the park."
sentence_embedding = embedder.encode(sentence)
print(f"Embedding for the sentence '{sentence}' :\n{sentence_embedding}")
print(len(sentence_embedding))
print(sentence_embedding.shape)
text = ["The cat is sleeping on the sofa.",
        "The dog is playing in the park.",
        "The bird is singing in the tree."]
text_embeddings = embedder.encode(text)
print(f"Embedding for text:\n{text_embeddings}")
print(len(text_embeddings))
print(text_embeddings.shape)
query = "What is the dog doing?"
query_embedding = embedder.encode(query)

score_1 = embedder.similarity(query_embedding, text_embeddings[0])
print(f"Similarity score 1 between query and sentence : {score_1}")
score_2 = embedder.similarity(query_embedding, text_embeddings[1])
print(f"Similarity score 2 between query and sentence : {score_2}")
score_3 = embedder.similarity(query_embedding, text_embeddings[2])
print(f"Similarity score 3 between query and sentence : {score_3}")




