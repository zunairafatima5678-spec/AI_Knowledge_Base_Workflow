import io
import os
import uuid
import requests
import html
import time
import re
import hashlib
import json
from typing import List, Optional
import psycopg2
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader, PdfWriter
from google import genai
from google.genai import types

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")
load_dotenv(dotenv_path=ENV_FILE, override=True)

def get_secret(key, default=None):
    """
      Streamlit Secrets take priority.
     Local .env is used as fallback.
    """
    try:
        value = st.secrets.get(key)
        if value not in (None, ""):
            return value
    except Exception:
        pass
    value = os.getenv(key)
    if value not in (None, ""):
        return value
    return default

GEMINI_API_KEY = (
    get_secret("GEMINI_API_KEY")
    or get_secret("GOOGLE_API_KEY")
)

DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
DB_CONFIG = {
    "host": get_secret("DB_HOST", "127.0.0.1"),
    "port": int(get_secret("DB_PORT", "5432")),
    "dbname": get_secret("DB_NAME", "company_rag"),
    "user": get_secret("DB_USER"),
    "password": get_secret("DB_PASSWORD"),
    "connect_timeout": 10,
    "sslmode": "require",
}

OLLAMA_BASE_URL = get_secret("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_EMBED_MODEL = "nomic-embed-text"
EMBEDDING_DIMENSIONS = 768
LLM_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150
TOP_K = 15
EMBEDDING_BATCH_SIZE = 25
EMBEDDING_RETRY_ATTEMPTS = 3
EMBEDDING_BATCH_DELAY_SECONDS = 0.1
APP_VECTOR_TABLE = "document_chunks_ollama_768"
N8N_VECTOR_TABLE = "n8n_vectors_ollama_768"
N8N_UPLOAD_WEBHOOK_URL = get_secret("N8N_UPLOAD_WEBHOOK_URL", "")
N8N_CHAT_WEBHOOK_URL = get_secret("N8N_CHAT_WEBHOOK_URL", "")

st.set_page_config(
    page_title="KnowSphere AI",
    page_icon="📚",
    layout="wide",
)

def load_css():
    css_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "style.css"
    )
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as css_file:
            st.markdown(
                f"<style>{css_file.read()}</style>",
                unsafe_allow_html=True
            )
load_css()

st.title("📚 KnowSphere AI")
st.caption(
    "Your AI-powered knowledge base for documents, "
    "research and intelligent question answering."
)

@st.cache_resource
def get_gemini_client():
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is missing in Streamlit Secrets or .env."
        )
    return genai.Client(api_key=GEMINI_API_KEY)
gemini_client = get_gemini_client()

def get_db_connection():
    if not DB_CONFIG["user"] or not DB_CONFIG["password"]:
        raise RuntimeError("DB_USER or DB_PASSWORD is missing.")
    conn = psycopg2.connect(**DB_CONFIG)
    return conn

def vector_literal(values):
    """
    Convert embedding list to pgvector-compatible text.
    """
    if len(values) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Wrong embedding dimensions: {len(values)}. "
            f"Expected {EMBEDDING_DIMENSIONS}."
        )
    return "[" + ",".join(str(float(v)) for v in values) + "]"

def get_embedding(
    text: str,
    task_type: str = "RETRIEVAL_DOCUMENT"
) -> List[float]:
    if not text or not text.strip():
        raise ValueError("Cannot embed empty text.")
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embed",
        json={"model": OLLAMA_EMBED_MODEL, "input": text},
        timeout=120
    )
    response.raise_for_status()
    embedding = response.json()["embeddings"][0]

    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Ollama returned {len(embedding)} dimensions "
            f"instead of {EMBEDDING_DIMENSIONS}."
        )
    return embedding

def get_embeddings_batch(
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT"
) -> List[List[float]]:
    """Create local Ollama embeddings in fast batches with zero rate limits."""
    if not texts:
        return []
    if any(not isinstance(item, str) or not item.strip() for item in texts):
        raise ValueError("Embedding input contains an empty or invalid text chunk.")

    all_embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start:start + EMBEDDING_BATCH_SIZE]
        last_error = None

        for attempt in range(EMBEDDING_RETRY_ATTEMPTS):
            try:
                response = requests.post(
                    f"{OLLAMA_BASE_URL}/api/embed",
                    json={"model": OLLAMA_EMBED_MODEL, "input": batch},
                    timeout=300
                )
                response.raise_for_status()
                batch_embeddings = response.json()["embeddings"]
                if len(batch_embeddings) != len(batch):
                    raise RuntimeError(
                        "Ollama returned an unexpected number of embeddings."
                    )
                for embedding in batch_embeddings:
                    if len(embedding) != EMBEDDING_DIMENSIONS:
                        raise ValueError("Embedding dimension mismatch.")
                all_embeddings.extend(batch_embeddings)
                last_error = None
                break
            except Exception as error:
                last_error = error
                if attempt == EMBEDDING_RETRY_ATTEMPTS - 1:
                    raise
                time.sleep(2)

        if last_error is not None:
            raise last_error
        if start + EMBEDDING_BATCH_SIZE < len(texts):
            time.sleep(EMBEDDING_BATCH_DELAY_SECONDS)
    return all_embeddings
def ensure_database_schema():
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS n8n_vectors_ollama_768 (
                id UUID PRIMARY KEY,
                text TEXT,
                metadata JSONB,
                embedding vector(768)
            );
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks_ollama_768 (
                id SERIAL PRIMARY KEY,
                document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INTEGER,
                page_number INTEGER,
                content TEXT,
                embedding vector(768),
                UNIQUE(document_id, chunk_index)
            );
        """)
        conn.commit()
    finally:
        cur.close()
        conn.close()
        ensure_database_schema()
def chunk_text(text: str) -> List[str]:
    chunks = []
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return chunks

    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])

        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks
def chunk_pdf_pages(reader):
    result = []
    chunk_index = 0

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_chunks = chunk_text(page_text)
        for chunk in page_chunks:
            result.append({
                "chunk_index": chunk_index,
                "page_number": page_number,
                "content": chunk
            })
            chunk_index += 1

    return result
def get_or_create_company(
    cur,
    company_name: str
) -> int:
    cur.execute(
        """
        SELECT id
        FROM companies
        WHERE LOWER(company_name) = LOWER(%s)
        """,
        (company_name,)
    )

    row = cur.fetchone()
    if row:
        return row[0]

    cur.execute(
        """
INSERT INTO companies (company_name)
        VALUES (%s)
        RETURNING id
        """,
        (company_name,)
    )
    return cur.fetchone()[0]

def _extract_json_object(raw_text: str) -> dict:
    """Safely extract the first JSON object from an LLM response."""
    if not raw_text:
        return {}
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    for index, character in enumerate(cleaned):
        if character == "{":
            try:
                data, _ = decoder.raw_decode(cleaned[index:])
                return data if isinstance(data, dict) else {}
            except json.JSONDecodeError:
                continue
    return {}

def classify_document(full_text: str) -> dict:
    sample = (full_text or "").strip()[:4000]
    if not sample:
        raise ValueError("The PDF contains no readable text to analyze.")

    prompt = f"""Read the document excerpt and return ONLY one valid JSON object.
Use exactly these keys:
- subject: short broad subject
- topics: array of 3-6 short topics
- organization: company/institution only when explicitly named; otherwise null
- summary: one concise sentence
The document may be about any subject. Do not assume it is a business document.
Do not add Markdown fences or text outside JSON.
DOCUMENT:
{sample}
"""
    response = gemini_client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )
    raw = response.text or ""
    data = _extract_json_object(raw)

    topics = data.get("topics", [])
    if isinstance(topics, str):
        topics = [item.strip() for item in re.split(r"[,;]", topics) if item.strip()]
    if not isinstance(topics, list):
        topics = []

    organization = data.get("organization")
    if isinstance(organization, str):
        organization = organization.strip() or None
    else:
        organization = None

    return {
        "subject": str(data.get("subject") or "Not identified").strip()[:160],
        "topics": [str(item).strip()[:100] for item in topics[:8] if str(item).strip()],
        "organization": str(organization)[:200] if organization else None,
        "summary": str(data.get("summary") or "").strip()[:600],
    }

def save_pdf_to_db(
    filename: str,
    chunks: List[dict],
    company_name: str,
    total_pages: int,
    full_text: str,
    insights: Optional[dict] = None
):
    file_hash = hashlib.sha256(
        full_text.encode("utf-8")
    ).hexdigest()

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT id
            FROM documents
            WHERE file_hash = %s
            """,
            (file_hash,)
        )

        if cur.fetchone():
            conn.rollback()
            return -1

        company_id = get_or_create_company(
            cur,
            company_name
        )

        cur.execute(
            """
            INSERT INTO documents (
                company_id,
                filename,
                file_hash,
                total_pages,
                status
            )
            VALUES (%s, %s, %s, %s, 'processing')
            RETURNING id
            """,
            (
                company_id,
                filename,
                file_hash,
                total_pages
            )
        )

        document_id = cur.fetchone()[0]
        texts = [item["content"] for item in chunks]
        embeddings = get_embeddings_batch(
            texts,
            task_type="RETRIEVAL_DOCUMENT"
        )

        for item, embedding in zip(chunks, embeddings):
            cur.execute(
                f"""
                INSERT INTO {APP_VECTOR_TABLE} (
                    document_id,
                    chunk_index,
                    page_number,
                    content,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s::vector)
                """,
                (
                    document_id,
                    item["chunk_index"],
                    item["page_number"],
                    item["content"],
                    vector_literal(embedding)
                )
            )

        insights = insights or {}
        cur.execute(
            """
            INSERT INTO document_insights
                (document_id, subject, topics, organization, summary)
            VALUES (%s, %s, %s::jsonb, %s, %s)
            ON CONFLICT (document_id) DO UPDATE SET
                subject = EXCLUDED.subject,
                topics = EXCLUDED.topics,
                organization = EXCLUDED.organization,
                summary = EXCLUDED.summary
            """,
            (document_id, insights.get("subject", "Not analyzed"),
             json.dumps(insights.get("topics", [])),
             insights.get("organization"), insights.get("summary", ""))
        )

        cur.execute(
            """
            UPDATE documents
            SET status = 'completed'
            WHERE id = %s
            """,
            (document_id,)
        )

        conn.commit()
        return len(chunks)
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()

def migrate_old_chunks():
    conn = get_db_connection()
    cur = conn.cursor()
    migrated = 0

    try:
        cur.execute("""
            SELECT
                dc.document_id,
                dc.chunk_index,
                dc.page_number,
                dc.content
            FROM document_chunks dc
            ORDER BY dc.document_id, dc.chunk_index
        """)

        old_chunks = cur.fetchall()
        if not old_chunks:
            return 0
        pending = []

        for row in old_chunks:
            document_id, chunk_index, page_number, content = row
            cur.execute(
                f"""
                SELECT 1
                FROM {APP_VECTOR_TABLE}
                WHERE document_id = %s
                  AND chunk_index = %s
                """,
                (document_id, chunk_index)
            )

            if not cur.fetchone():
                pending.append(row)

        if not pending:
            return 0

        texts = [row[3] for row in pending]
        embeddings = get_embeddings_batch(
            texts,
            task_type="RETRIEVAL_DOCUMENT"
        )

        for row, embedding in zip(pending, embeddings):
            document_id, chunk_index, page_number, content = row
            cur.execute(
                f"""
                INSERT INTO {APP_VECTOR_TABLE} (
                    document_id,
                    chunk_index,
                    page_number,
                    content,
                    embedding
                )
                VALUES (%s, %s, %s, %s, %s::vector)
                ON CONFLICT (document_id, chunk_index)
                DO NOTHING
                """,
                (
                    document_id,
                    chunk_index,
                    page_number,
                    content,
                    vector_literal(embedding)
                )
            )

            migrated += cur.rowcount
        conn.commit()
        return migrated
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()

def sync_n8n_to_documents():
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT DISTINCT metadata->>'source' AS filename,
                   MAX((metadata->>'total_pages')::int) AS total_pages
            FROM n8n_vectors_ollama_768
            WHERE metadata->>'source' IS NOT NULL
            GROUP BY metadata->>'source'
        """)
        n8n_files = cur.fetchall()

        for filename, total_pages in n8n_files:
            cur.execute("SELECT id FROM documents WHERE filename = %s", (filename,))
            row = cur.fetchone()
            if not row:
                cur.execute("SELECT id FROM companies WHERE company_name = 'n8n Upload'")
                company = cur.fetchone()
                if not company:
                    cur.execute("INSERT INTO companies (company_name) VALUES ('n8n Upload') RETURNING id")
                    company_id = cur.fetchone()[0]
                else:
                    company_id = company[0]

                cur.execute("""
                    INSERT INTO documents (company_id, filename, file_hash, total_pages, status)
                    VALUES (%s, %s, %s, %s, 'completed')
                    RETURNING id
                """, (company_id, filename, f"n8n-{filename}", total_pages or 1))
                doc_id = cur.fetchone()[0]
            else:
                doc_id = row[0]
                cur.execute("UPDATE documents SET total_pages = %s WHERE id = %s", (total_pages or 1, doc_id))

            cur.execute("SELECT subject FROM document_insights WHERE document_id = %s", (doc_id,))
            existing = cur.fetchone()
            if not existing or not existing[0] or existing[0] in ('Pending', 'General Document', 'Not analyzed', 'Not identified'):
                cur.execute("""
                    SELECT text FROM n8n_vectors_ollama_768
                    WHERE metadata->>'source' = %s
                    ORDER BY id LIMIT 5
                """, (filename,))
                texts = [r[0] for r in cur.fetchall() if r[0]]
                full_text = "\n".join(texts)
                if full_text.strip():
                    try:
                        insights = classify_document(full_text)
                        cur.execute("""
                            INSERT INTO document_insights (document_id, subject, topics, organization, summary)
                            VALUES (%s, %s, %s::jsonb, %s, %s)
                            ON CONFLICT (document_id) DO UPDATE SET
                                subject = EXCLUDED.subject,
                                topics = EXCLUDED.topics,
                                organization = EXCLUDED.organization,
                                summary = EXCLUDED.summary
                        """, (doc_id, insights.get("subject", "Not analyzed"),
                              json.dumps(insights.get("topics", [])),
                              insights.get("organization"), insights.get("summary", "")))
                    except Exception:
                        pass
        conn.commit()
    except Exception:
        conn.rollback()
    finally:
        cur.close()
        conn.close()

def fetch_documents():
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
            SELECT d.id, d.filename, c.company_name, d.total_pages, d.created_at,
                   1 AS gemini_chunks,
                   COALESCE(di.subject, 'Not analyzed') AS subject,
                   COALESCE(di.topics, '[]'::jsonb) AS topics,
                   di.organization, di.summary
            FROM documents d
            LEFT JOIN companies c ON d.company_id = c.id
            LEFT JOIN document_insights di ON di.document_id = d.id
            ORDER BY d.created_at DESC
        """)
        docs = cur.fetchall()
        if not docs:
            cur.execute("""
                SELECT DISTINCT metadata->>'source' AS filename
                FROM n8n_vectors_ollama_768
                WHERE metadata->>'source' IS NOT NULL
            """)
            n8n_docs = cur.fetchall()
            docs = []
            for i, row in enumerate(n8n_docs, start=1):
                docs.append((i, row[0], "n8n Upload", 0, None, 1, "Not analyzed", "[]", None, ""))
        return docs
    except Exception as e:
        st.error(f"Database query failed: {str(e)[:400]}")
        return []
    finally:
        cur.close()
        conn.close()

def delete_document(document_id: int, filename: str):
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "DELETE FROM n8n_vectors_ollama_768 WHERE metadata->>'source' = %s OR metadata->>'fileName' = %s",
            (filename, filename)
        )
        cur.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()

def reanalyze_document(document_id: int, filename: str) -> dict:
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            f"""SELECT content FROM {APP_VECTOR_TABLE}
                WHERE document_id = %s ORDER BY chunk_index LIMIT 20""",
            (document_id,),
        )
        rows = cur.fetchall()
        document_text = "\n".join(r[0] for r in rows if r and r[0])

        if not document_text.strip():
            cur.execute(
                """SELECT text FROM n8n_vectors_ollama_768
                   WHERE metadata->>'source' = %s
                   ORDER BY id LIMIT 20""",
                (filename,),
            )
            rows = cur.fetchall()
            document_text = "\n".join(r[0] for r in rows if r and r[0])

        if not document_text.strip():
            raise ValueError("No indexed text found for this PDF.")

        insights = classify_document(document_text)
        cur.execute(
            """
            INSERT INTO document_insights (document_id, subject, topics, organization, summary)
            VALUES (%s, %s, %s::jsonb, %s, %s)
            ON CONFLICT (document_id) DO UPDATE SET
                subject = EXCLUDED.subject,
                topics = EXCLUDED.topics,
                organization = EXCLUDED.organization,
                summary = EXCLUDED.summary
            """,
            (document_id, insights["subject"], json.dumps(insights["topics"]),
             insights["organization"], insights["summary"]),
        )
        conn.commit()
        return insights
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()

def search_chunks(
    question: str,
    doc_id: Optional[int] = None
):
    query_embedding = get_embedding(
        question,
        task_type="RETRIEVAL_QUERY"
    )
    query_vector = vector_literal(query_embedding)
    results = []
    conn = get_db_connection()
    cur = conn.cursor()

    try:
        if doc_id is not None:
            cur.execute(
                f"""
                SELECT
                    gc.content,
                    d.filename,
                    gc.page_number,
                    gc.embedding <=> %s::vector AS distance
                FROM {APP_VECTOR_TABLE} gc
                JOIN documents d
                    ON d.id = gc.document_id
                WHERE gc.document_id = %s
                ORDER BY distance
                LIMIT %s
                """,
                (query_vector, doc_id, TOP_K)
            )
        else:
            cur.execute(
                f"""
                SELECT
                    gc.content,
                    d.filename,
                    gc.page_number,
                    gc.embedding <=> %s::vector AS distance
                FROM {APP_VECTOR_TABLE} gc
                JOIN documents d
                    ON d.id = gc.document_id
                ORDER BY distance
                LIMIT %s
                """,
                (query_vector, TOP_K)
            )

        for row in cur.fetchall():
            results.append({
                "content": row[0],
                "source": row[1],
                "page": row[2],
                "distance": float(row[3]),
                "origin": "Streamlit"
            })

        if doc_id is None:
            cur.execute("""
                SELECT EXISTS (
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                      AND table_name = %s
                )
            """, (N8N_VECTOR_TABLE,))
            n8n_table_exists = cur.fetchone()[0]
        if n8n_table_exists:
            cur.execute(f"""
                SELECT
                    text,
                    metadata,
                    embedding <=> %s::vector AS distance
                FROM {N8N_VECTOR_TABLE}
                ORDER BY distance
                LIMIT %s
            """, (query_vector, TOP_K))

            for row in cur.fetchall():
                metadata = row[1]
                if isinstance(metadata, dict):
                    source = (
                        metadata.get("source")
                        or metadata.get("fileName")
                        or "n8n document"
                    )
                    page_num = metadata.get("page_number")
                else:
                    source = "n8n document"
                    page_num = None
                results.append({
                    "content": row[0],
                    "source": str(source),
                    "page": page_num,
                    "distance": float(row[2]),
                    "origin": "n8n"
                })

        results.sort(key=lambda item: item["distance"])
        return results[:TOP_K]

    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()

def save_chat(
    question: str,
    answer: str,
    doc_ids: List[int]
):
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            INSERT INTO chat_history (
                question,
                answer,
                source_document_ids
            )
            VALUES (%s, %s, %s)
            """,
            (question, answer, doc_ids)
        )
        conn.commit()
    finally:
        cur.close()
        conn.close()

def fix_year_value_pairs(context: str) -> str:
    pattern = (
        r"(\d[\d,\\.]*\s*(?:mn|%|KT|bn)?)"
        r"\s*(20\d{2})\s+"
        r"(\d[\d,\\.]*\s*(?:mn|%|KT|bn)?)"
        r"\s*(20\d{2})"
    )
    def replace(match):
        val1, year1, val2, year2 = match.groups()
        return f"{year1}: {val1.strip()} | {year2}: {val2.strip()}"
    return re.sub(pattern, replace, context, flags=re.IGNORECASE)

def ask_llm(question: str, context: str) -> str:
    context = fix_year_value_pairs(context)
    years = re.findall(r"20\d{2}", question)
    if years:
        year_text = ", ".join(years)
        year_rule = f"""
        YEAR FILTER RULE:
        User ne ye saal poocha hai: {year_text}
        1. Sirf requested year ki value do.
        2. Doosre years ki value mat do.
        3. Agar requested year context mein nahi hai,
           to clearly batao ke year available nahi hai.
        """
    else:
        year_rule = """
        YEAR FILTER RULE:
        User ne koi specific year nahi poocha.
        Context mein available relevant years provide karo.
        """

    prompt = f"""
You are KnowSphere AI, an accurate document research assistant.
Answer ONLY from the supplied context.
Never invent facts, numbers, dates or financial values.
{year_rule}

TABLE ANALYSIS RULE:
Before answering, inspect how the data is organized.
Check:
- Whether years appear in column headings or rows.
- Whether values appear below or beside the year.
- Whether the table uses multiple reporting years.
- Whether units are mn, bn, %, KT or another unit.
Match each metric to its correct year.
Do not guess table relationships.
If information is missing, say it is not available
in the supplied documents.
CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""
    response = gemini_client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )
    answer = response.text or ""
    if not answer.strip():
        return "I could not generate an answer from the retrieved document content."
    return answer.strip()

st.sidebar.header("📤 Upload New PDF")
st.sidebar.caption("Add a document from any subject or industry.")
uploaded_file = st.sidebar.file_uploader("Choose a PDF", type=["pdf"])
PAGES_PER_BATCH = 10
BATCH_DELAY_SECONDS = 2

def delete_n8n_chunks(filename: str):
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "DELETE FROM n8n_vectors_ollama_768 WHERE metadata->>'source' = %s",
            (filename,),
        )
        conn.commit()
    finally:
        cur.close()
        conn.close()

def upload_pdf_in_batches(file_bytes: bytes, filename: str) -> int:
    reader = PdfReader(io.BytesIO(file_bytes))
    total_pages = len(reader.pages)
    delete_n8n_chunks(filename)
    progress = st.sidebar.progress(0.0, text="Uploading...")

    for start in range(0, total_pages, PAGES_PER_BATCH):
        end = min(start + PAGES_PER_BATCH, total_pages)
        writer = PdfWriter()
        for i in range(start, end):
            writer.add_page(reader.pages[i])
        buf = io.BytesIO()
        writer.write(buf)

        files = {"data": (filename, buf.getvalue(), "application/pdf")}
        data = {"total_pages": total_pages}
        for attempt in range(3):
            try:
                r = requests.post(N8N_UPLOAD_WEBHOOK_URL, files=files, data=data, timeout=600)
                r.raise_for_status()
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(5)
        progress.progress(end / total_pages, text=f"Pages {end}/{total_pages} done")
        time.sleep(BATCH_DELAY_SECONDS)
    progress.empty()
    return total_pages

CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150
EMBEDDING_BATCH_SIZE = 25
EMBEDDING_BATCH_DELAY_SECONDS = 0.1

def ingest_pdf_direct(file_bytes: bytes, filename: str) -> int:
    reader = PdfReader(io.BytesIO(file_bytes))
    total_pages = len(reader.pages)

    chunks = []
    for c in chunk_pdf_pages(reader):
        clean = re.sub(r"[\x00-\x1f\x7f-\x9f\ue000-\uf8ff\ufffd]", " ", c["content"])
        clean = re.sub(r"\s+", " ", clean).strip()
        if len(clean) >= 20:
            c["content"] = clean
            chunks.append(c)
    if not chunks:
        raise ValueError("PDF mein readable text nahi mila.")

    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*) FROM n8n_vectors_ollama_768 WHERE metadata->>'source' = %s",
        (filename,)
    )
    already_done = cur.fetchone()[0] or 0
    if already_done >= len(chunks):
        cur.close()
        conn.close()
        return len(chunks)

    progress = st.sidebar.progress(already_done / len(chunks), text=f"Resuming from {already_done}/{len(chunks)}...")
    STEP = 25
    try:
        for s in range(already_done, len(chunks), STEP):
            part = chunks[s:s + STEP]
            embs = get_embeddings_batch([c["content"] for c in part])
            for c, e in zip(part, embs):
                meta = {
                    "source": filename,
                    "subject": "Pending",
                    "total_pages": total_pages,
                    "page_number": c["page_number"],
                }
                cur.execute(
                    """INSERT INTO n8n_vectors_ollama_768 (id, text, metadata, embedding)
                       VALUES (%s, %s, %s::jsonb, %s::vector)""",
                    (str(uuid.uuid4()), c["content"], json.dumps(meta), vector_literal(e)),
                )
            conn.commit()
            done = min(s + STEP, len(chunks))
            progress.progress(done / len(chunks), text=f"Chunks {done}/{len(chunks)} done")
            time.sleep(EMBEDDING_BATCH_DELAY_SECONDS)
    except Exception:
        conn.rollback()
        cur.close()
        conn.close()
        raise
    cur.close()
    conn.close()
    progress.empty()
    return len(chunks)
import requests
if uploaded_file is not None and st.sidebar.button("Ingest PDF", type="primary"):
    try:
        #upload_pdf_in_batches(uploaded_file.getvalue(), uploaded_file.name)
        ingest_pdf_direct(uploaded_file.getvalue(), uploaded_file.name)
        st.sidebar.success("PDF uploaded successfully!")
        st.rerun()
    except Exception as error:
        st.sidebar.error(f"Upload failed: {str(error)[:400]}")
with st.sidebar.expander("Maintenance: old data migration"):
    st.caption("Re-embed old 384-dimensional records. Existing records remain unchanged.")
    if st.button("Re-embed Existing 384 Chunks", key="migrate_old_chunks"):
        try:
            with st.spinner("Migrating old document chunks..."):
                migrated = migrate_old_chunks()
            st.success(f"{migrated} old chunks migrated.")
        except Exception as error:
            st.error(f"Migration failed: {str(error)[:400]}")
sync_n8n_to_documents()
try:
    docs = fetch_documents()
except Exception as e:
    st.warning(f"n8n sync failed: {str(e)[:300]}")
    docs = []

selected_doc_id = None
selected_doc = None
if docs:
    doc_options = {f"{doc[1]}": doc[0] for doc in docs}
    selected_label = st.selectbox("Select a PDF", list(doc_options.keys()), key="selected_pdf")
    selected_doc_id = doc_options[selected_label]
    selected_doc = next((doc for doc in docs if doc[0] == selected_doc_id), None)

col1, col2, col3 = st.columns(3)
col1.markdown(
    f"<div class='ks-stat ks-stat-blue'><div class='ks-stat-label'>Uploaded Documents</div><div class='ks-stat-value'>{len(docs)}</div><div class='ks-stat-note'>Documents in your knowledge base</div></div>",
    unsafe_allow_html=True
)
selected_pages = int(selected_doc[3] or 0) if selected_doc else 0
col2.markdown(
    f"<div class='ks-stat ks-stat-purple'><div class='ks-stat-label'>Pages in Selected PDF</div><div class='ks-stat-value'>{selected_pages if selected_doc else '—'}</div><div class='ks-stat-note'>Page count for this PDF only</div></div>",
    unsafe_allow_html=True
)
subject = (selected_doc[6] if selected_doc else "Select a PDF") or "Not analyzed"
col3.markdown(
    f"<div class='ks-stat ks-stat-mint'><div class='ks-stat-label'>Detected Subject</div><div class='ks-stat-value ks-subject-value'>{html.escape(str(subject))}</div><div class='ks-stat-note'>AI document classification</div></div>",
    unsafe_allow_html=True
)

st.markdown("### 📁 Your Documents")
if docs:
    for doc in docs:
        with st.container():
            topics = doc[7] if len(doc) > 7 else []
            if isinstance(topics, str):
                try: topics = json.loads(topics)
                except Exception: topics = []
            topic_text = " · ".join(str(x) for x in (topics or [])[:5])
            status = "Indexed" if int(doc[5] or 0) > 0 else "Processing required"
            st.markdown(
                f"<div class='ks-document'><div class='ks-document-icon'>PDF</div><div class='ks-document-info'><div class='ks-document-title'>{html.escape(str(doc[1]))}</div><div class='ks-document-meta'>{int(doc[3] or 0)} pages · {html.escape(str(doc[6] or 'Subject not analyzed'))}"
                + (f" · {html.escape(topic_text)}" if topic_text else "")
                + f"</div></div><div class='ks-document-status'>{status}</div></div>",
                unsafe_allow_html=True
            )
else:
    st.info("Your knowledge base is empty. Upload your first PDF from the light-blue sidebar.")

if selected_doc:
    with st.expander("Document insights", expanded=False):
        st.markdown(f"**Subject:** {selected_doc[6] or 'Not analyzed'}")
        if selected_doc[8]:
            st.markdown(f"**Organization identified:** {selected_doc[8]}")
        if selected_doc[9]:
            st.write(selected_doc[9])
        topics = selected_doc[7] or []
        if isinstance(topics, str):
            try: topics = json.loads(topics)
            except Exception: topics = []
        if topics:
            st.markdown("**Topics:** " + " · ".join(str(x) for x in topics))

        if st.button(f"Delete - {selected_doc[1]}", key=f"delete_{selected_doc[0]}"):
          delete_document(int(selected_doc[0]), str(selected_doc[1]))
          st.success("Deleted from both App and n8n tables!")
          st.rerun()    

        if st.button("Analyze Subject Again", key=f"reanalyze_{selected_doc_id}"):
            try:
                with st.spinner("Analyzing this PDF again..."):
                 reanalyze_document(int(selected_doc_id), str(selected_doc[1]))  
                st.success("Document subject and topics updated successfully.")
                st.rerun()
            except Exception as error:
                st.error(f"Re-analysis failed: {str(error)[:400]}")

st.divider()
st.subheader("💬 Ask KnowSphere AI")

question = st.text_input(
    "Enter your question",
    placeholder="Example: What was the total revenue in 2023?"
)
import requests
if st.button("Get Answer", type="primary") and question.strip():
    if not N8N_CHAT_WEBHOOK_URL:
        st.error("N8N_CHAT_WEBHOOK_URL is not set.")
    elif not selected_doc:
        st.error("No document selected.")
    else:
        try:
            with st.spinner("Searching selected PDF and generating answer..."):
                response = requests.post(
                    N8N_CHAT_WEBHOOK_URL,
                    json={
                        "chatInput": question,
                        "question": question,
                        "pdf_name": selected_doc[1] if selected_doc else "",
                        "doc_id": int(selected_doc_id) if selected_doc_id else None,
                        "filename": selected_doc[1] if selected_doc else ""
                    },
                    timeout=300
                )
                response.raise_for_status()
                data = response.json()
                answer = data.get("output") or data.get("answer") or data.get("text") or str(data)

            st.markdown("### ✅ Answer")
            st.write(answer)

            # --- SOURCE OF CHUNK & PAGE NUMBER DISPLAY (Local + Cloud Compatible) ---
            source_rows = []
            try:
                q_emb = get_embedding(question, task_type="RETRIEVAL_QUERY")
                q_vec = vector_literal(q_emb)
                conn = get_db_connection()
                cur = conn.cursor()
                cur.execute(
                    f"""
                    SELECT text, metadata
                    FROM {N8N_VECTOR_TABLE}
                    WHERE metadata->>'source' = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT 4
                    """,
                    (selected_doc[1], q_vec)
                )
                source_rows = cur.fetchall()
                cur.close()
                conn.close()
            except Exception:
                # Streamlit Cloud fallback (jab local Ollama available na ho)
                try:
                    keywords = [
                        w for w in re.findall(r"\b[a-zA-Z0-9]{4,}\b", question)
                        if w.lower() not in {"what", "when", "where", "which", "were", "have", "from", "with", "that", "this", "about"}
                    ]
                    search_word = f"%{keywords[0]}%" if keywords else "%"
                    conn = get_db_connection()
                    cur = conn.cursor()
                    cur.execute(
                        f"""
                        SELECT text, metadata
                        FROM {N8N_VECTOR_TABLE}
                        WHERE metadata->>'source' = %s AND text ILIKE %s
                        LIMIT 4
                        """,
                        (selected_doc[1], search_word)
                    )
                    source_rows = cur.fetchall()
                    cur.close()
                    conn.close()
                except Exception:
                    pass

            if source_rows:
                with st.expander("📄 Source Chunks & Page Numbers", expanded=True):
                    for idx, (chunk_text_val, meta) in enumerate(source_rows, start=1):
                        meta = meta if isinstance(meta, dict) else {}
                        src_file = meta.get("source", selected_doc[1])
                        page_num = meta.get("page_number", "N/A")
                        st.markdown(f"**Chunk {idx}** — 📁 `{src_file}` | 📖 **Page:** `{page_num}`")
                        st.caption(chunk_text_val[:350] + ("..." if len(chunk_text_val) > 350 else ""))
                        if idx < len(source_rows):
                            st.divider()

        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {str(e)}")
