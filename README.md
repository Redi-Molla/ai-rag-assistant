# Local AI-Powered RAG Query Pipeline

A lightweight, local Retrieval-Augmented Generation (RAG) pipeline built using Python and Hugging Face Transformers. The system reads an internal knowledge base file, processes the context natively, and uses an open-source language model to accurately answer targeted queries based strictly on the provided text.

## Features

- **100% Local Execution:** Utilizes the highly optimized `Qwen/Qwen2.5-0.5B-Instruct` model to generate responses directly on your machine without external API dependencies.
- **Self-Contained Data Source:** Automatically initializes, structures, and processes a local data file (`sample_knowledge_base.txt`).
- **Strict Fact Alignment:** Features specific prompt constraints to enforce accurate timeline tracking and prevent model hallucinations.

## Prerequisites

Ensure you have Python installed, then install the required dependencies:

```bash
pip install transformers torch sentencepiece
```
