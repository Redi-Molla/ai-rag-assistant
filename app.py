import os
import warnings
# Silence system framework logs completely
warnings.filterwarnings("ignore")

from transformers import pipeline

# 1. Setup text file about your university track as the data source
sample_doc_path = "sample_knowledge_base.txt"
with open(sample_doc_path, "w", encoding="utf-8") as f:
    f.write(
        "Hi, my name is Rediet Molla. I am a second-year Computer Science student "
        "transitioning to York University's Lassonde School of Engineering this upcoming Fall for the "
        "Digital Technologies program. I am a full-stack developer with a solid foundation in both frontend "
        "and backend development. On the frontend, I am proficient in building responsive interfaces using React, "
        "JavaScript, and modern styling tools. On the backend, I have practical experience working with Node.js "
        "and managing relational databases with SQL/MySQL infrastructure. I led a development team of 5 people to build full-stack application features, "
        "coordinating API connections and frontend layouts to reduce system errors. I also have professional experience "
        "troubleshooting device connectivity and network provisioning issues at Bell Canada."
        "Currently, I am working as an IT Intern at the Workplace Safety & Insurance Board (WSIB), where I am gaining direct exposure to enterprise "
        "Azure environments, containerizing services with Docker, and analyzing legacy on-premise tech stacks. "
        
    )

print("--- Step 1: Processing Document Chunks (Native Python) ---")
with open(sample_doc_path, "r", encoding="utf-8") as f:
    document_text = f.read()

# Native string splitting to create chunks
chunks = [document_text[i:i+1500] for i in range(0, len(document_text), 1500)]

print("--- Step 2: Executing Vector/Keyword Retrieval ---")
query = "What tools does Rediet use for frontend and backend development, and what did she do at her previous development role?"
# query = "Which university program is Rediet joining this Fall?"


# Scans  chunks natively for the highest keyword alignment matching the query
context_text = chunks[0]
max_matches = 0
for chunk in chunks:
    matches = sum(1 for word in query.split() if word.lower() in chunk.lower())
    if matches > max_matches:
        max_matches = matches
        context_text = chunk

print("--- Step 3: Loading Local Text Generation Pipeline ---")
generator = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")

print("--- Step 4: Generating RAG Response ---")
prompt = (
    f"Context:\n{context_text}\n\n"
    f"Question: {query}\n\n"
    f"Answer using <100 characters using ONLY the context provided. Pay strict attention to time indicators to maintain a chronologically accurate timeline.\nAnswer:"
)

# Runs the text generation
outputs = generator(prompt, max_new_tokens=100, do_sample=False)
system_answer = outputs[0]["generated_text"].split("Answer:")[-1].strip()

print(f"\n[Query]: {query}")
#print(f"[Retrieved Context]: {context_text}")
print(f"[System Answer]: {system_answer}\n")