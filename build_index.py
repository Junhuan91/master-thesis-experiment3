#!/usr/bin/env python
# coding: utf-8

# In[ ]:


from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from build_nodes import nodes

#  set embedding model
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
Settings.embed_model = embed_model

# build index from structured nodes
index = VectorStoreIndex(nodes)

print("Index built successfully!")

# test retrieval
retriever = index.as_retriever(similarity_top_k=20)

results = retriever.retrieve("I feel tired all the time and I cannot concentrate at work")

print("\nRetrieved Nodes:\n")


for r in results:
    print("Score:", r.score)
    print("Metadata:", r.node.metadata)
    print("Preview:\n", r.node.get_content()[:400])
    print("=" * 60)

