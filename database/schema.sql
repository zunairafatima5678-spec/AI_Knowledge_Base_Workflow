CREATE EXTENSION IF NOT EXISTS vector;

-- Company records
CREATE TABLE IF NOT EXISTS companies (
    id SERIAL PRIMARY KEY,
    company_name VARCHAR(255) UNIQUE NOT NULL,
    industry VARCHAR(150),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- PDF documents
CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    company_id INTEGER REFERENCES companies(id) ON DELETE CASCADE,
    filename VARCHAR(255) NOT NULL,
    file_hash VARCHAR(64) UNIQUE,
    publication_year INTEGER,
    total_pages INTEGER,
    status VARCHAR(30) DEFAULT 'uploaded',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- AI-generated document insights (Subject, Topics, Organization, Summary)
CREATE TABLE IF NOT EXISTS document_insights (
    document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    subject TEXT,
    topics JSONB,
    organization TEXT,
    summary TEXT
);

-- Legacy 384-dim chunks table (kept for backward compatibility)
CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER,
    content TEXT NOT NULL,
    embedding vector(384),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- App 768-dim Ollama vector chunks
CREATE TABLE IF NOT EXISTS document_chunks_ollama_768 (
    id SERIAL PRIMARY KEY,
    document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER,
    content TEXT NOT NULL,
    embedding vector(768),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(document_id, chunk_index)
);

-- n8n 768-dim Ollama vector store table
CREATE TABLE IF NOT EXISTS n8n_vectors_ollama_768 (
    id UUID PRIMARY KEY,
    text TEXT,
    metadata JSONB,
    embedding vector(768)
);

-- User questions and answers
CREATE TABLE IF NOT EXISTS chat_history (
    id SERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    answer TEXT,
    source_document_ids INTEGER[],
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Vector similarity indexes (HNSW for fast search on 1000+ pages)
CREATE INDEX IF NOT EXISTS document_chunks_ollama_768_idx
ON document_chunks_ollama_768
USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS n8n_vectors_ollama_768_idx
ON n8n_vectors_ollama_768
USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS documents_company_idx
ON documents(company_id);
