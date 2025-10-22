from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.llama_cpp import LlamaCPP
from typing import Callable, Tuple

from llama_index.core import Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from llama_cpp import Llama   # or your wrapper
from chromadb import PersistentClient

from pathlib import Path
from llama_index.core import SummaryIndex, VectorStoreIndex, StorageContext, load_index_from_storage

from llama_index.vector_stores.chroma import ChromaVectorStore

from llama_index.core.readers import SimpleDirectoryReader
from llama_index.readers.file import PDFReader

import re, hashlib
from llama_index.core.chat_engine.types import ChatMessage
import time

from sqlalchemy import create_engine
import pandas as pd
import textwrap

# --- Local embedding model ---
Settings.embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

ToolFn = Callable[[str], str]

MODEL_PATH = r"C:\ai\models\mistral-7b-instruct-v0.2.Q4_K_M.gguf"

Settings.llm = LlamaCPP(
    model_path=MODEL_PATH,
    temperature=0.1,
    context_window=32768,
    max_new_tokens=512,
    verbose=False
)

llmdb = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_threads=8,
    n_gpu_layers=35,
    verbose=False
)

async def create_doc_tools_with_storage(
    document_fp: str | Path,
    doc_name: str,
    verbose: bool = False,
) -> Tuple[ToolFn, ToolFn]:
    """
    Build or load a persistent local Chroma-based VectorStoreIndex and SummaryIndex.
    Data is stored in ./storage/<doc_name>/vector_index.
    """
    persist_dir = Path("storage") / doc_name
    persist_dir.mkdir(parents=True, exist_ok=True)

    vector_store_dir = persist_dir / "vector_index"

    # ---- CHANGED: detect if vector index already exists
    index_exists = any(vector_store_dir.iterdir())       ### CHANGED

    # ---- Only load & split documents if we need to create a new index
    documents = []
    nodes = []
    if not index_exists:                                  ### CHANGED
        doc_path = Path(document_fp)
        if doc_path.is_file() and doc_path.suffix.lower() == ".pdf":
            if verbose:
                print("Loading PDF…")                     ### CHANGED
            documents = PDFReader().load_data(file=str(doc_path))
        elif doc_path.is_dir():
            if verbose:
                print("Loading directory…")               ### CHANGED
            documents = SimpleDirectoryReader(str(doc_path)).load_data()
        else:
            raise ValueError(f"{document_fp} is not a valid PDF file or directory")

        if verbose:
            print("Splitting into nodes…")                ### CHANGED
        splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)
        nodes = splitter.get_nodes_from_documents(documents)

    # ---- Create a local embedded chroma client and collection
    client = PersistentClient(path=str(vector_store_dir))
    collection = client.get_or_create_collection(name=f"{doc_name}_collection")
    vector_store = ChromaVectorStore(chroma_collection=collection)

    # ---- Build or load the vector index
    if index_exists:                                      ### CHANGED
        if verbose:
            print("Loading existing Chroma VectorStoreIndex...")
        vector_index = VectorStoreIndex.from_vector_store(vector_store)
    else:
        if verbose:
            print("Creating new Chroma VectorStoreIndex...")
        vector_index = VectorStoreIndex.from_documents(nodes, vector_store=vector_store)
        # client.persist()   # optional: explicit persist

    # ---- Summary index
    summary_store_dir = persist_dir / "summary_index"
    if (summary_store_dir / "index_store.json").exists():
        storage_context = StorageContext.from_defaults(persist_dir=str(summary_store_dir))
        summary_index = load_index_from_storage(storage_context)
    else:
        if verbose:
            print("Creating new SummaryIndex…")           ### CHANGED
        summary_index = SummaryIndex.from_documents(nodes if nodes else documents)
        summary_index.storage_context.persist(persist_dir=str(summary_store_dir))

    # ---- Query engines
    summary_query_engine = summary_index.as_query_engine(
        response_mode="tree_summarize",
        use_async=True,
    )
    vector_query_engine = vector_index.as_query_engine(similarity_top_k=2)

    # ---- Tools
    def vector_tool(query: str) -> str:
        """Retrieve specific context from the document."""
        return vector_query_engine.query(query).response

    def summary_tool(query: str) -> str:
        """Answer summarization questions about the document."""
        return summary_query_engine.query(query).response

    vector_tool.__name__ = "vector_tool"
    summary_tool.__name__ = "summary_tool"

    return vector_tool, summary_tool

def create_db_tool(conn_str: str, verbose: bool = False):
    DATA_DICTIONARY = textwrap.dedent("""
    You are an expert SQL generator.

    Database schema:
    Table: yearly_sales
    Purpose: Stores sales transactions.
    Columns:
    - id (INTEGER): Unique identifier for each sale.
    - sale_date (DATE): Date of the sale (years 2020–2025 present).
    - amount (DECIMAL(10,2)): Sale amount in USD.
    Notes:
    - This table is independent; it has no foreign keys or references to any company or employee table.
    - Do NOT assume the existence of any other columns such as 'company_id', 'employee_id', or similar.
    - Only the columns listed above exist in this table.
                                             
    Table: company
    Purpose: Stores information about each company.
    Columns:
    - company_id (INT): Unique identifier for each company (primary key, auto-increment).
    - company_name (VARCHAR(100)): Official name of the company (unique, not null).
    - headquarters (VARCHAR(100)): City or region where the company is headquartered.
    - founded_year (INT): Year the company was founded.

    Table: employee
    Purpose: Stores details of employees and links them to their company.
    Columns:
    - employee_id (INT): Unique identifier for each employee (primary key, auto-increment).
    - company_id (INT): References company.company_id to indicate the employer (foreign key, not null).
    - first_name (VARCHAR(50)): Employee’s first name.
    - last_name (VARCHAR(50)): Employee’s last name.
    - role (VARCHAR(50)): Job title or position of the employee.
    - salary (DECIMAL(10,2)): Employee’s salary in USD.
    - hire_date (DATE): Date the employee was hired (YYYY-MM-DD).

    Rules:
    1. Always output **one valid MySQL query only**, no explanations.
    2. For any question involving a specific year or range,
        **ALWAYS** filter using `YEAR(sale_date)` or `EXTRACT(YEAR FROM sale_date)`.
        ❌ Never use LIKE or string comparison on `sale_date`.
    3. For “total sales” questions, use `SUM(amount)` and `GROUP BY` if needed.
    4. Do not include ```sql fences or commentary.
    5. ❌ Do not include ORDER BY for queries that return a single aggregate value.
    6. ❌ Do not reference any columns not explicitly defined above. 
    7. Only use the columns listed in the table definition above.
    8. ❌ Do not use column names that are not defined against each table. 
    9. Do not assume foreign keys, additional columns, or any other tables unless explicitly mentioned. 
    10.For any query returning the `amount` column, **always format the value with two decimal places and prefix with the currency** (e.g., "USD 1234.56" or "INR 98765.43").                 
    """)


    llm = llmdb
    # --- CHANGED: create a single engine once ---
    engine = create_engine(conn_str, pool_pre_ping=True)   ### CHANGED

    def clean_sql(raw_sql: str) -> str:
        lines = raw_sql.splitlines()
        cleaned = []
        for line in lines:
            line = line.strip()
            if not line or line.startswith("```"):
                continue
            if line.lower().startswith(("sql query:", "answer:")):
                continue
            if line.startswith("--"):
                continue
            cleaned.append(line)
        return " ".join(cleaned).rstrip(";")
    
    def db_tool(nl_question: str) -> str:
        prompt = f"{DATA_DICTIONARY}\nUser Question: {nl_question}\nSQL Query:"
        response = llm(prompt, max_tokens=256, stop=["\n\n"], temperature=0.1)
        raw_sql = response["choices"][0]["text"].strip()
        sql_query = clean_sql(raw_sql)
        #print(f'***************   raw_sql:{raw_sql}')
        #print(f'***************   sql_query:{sql_query}')
        if verbose:
            print("Generated SQL:", sql_query)

        if len(sql_query)==0:
            return "Nil"

        # Escape '%' for PyMySQL to avoid TypeError
        sql_query = sql_query.replace("%", "%%")

        # --- CHANGED: reuse the persistent engine ---
        df = pd.read_sql(sql_query, engine)                ### CHANGED

        if df.empty:
            result_text = "Nil"
        elif df.shape == (1, 1):
            result_text = str(df.iat[0, 0])
        else:
            result_text = df.to_markdown(index=False)
        return result_text

    return db_tool

def canonical_key(text: str) -> str:
    """
    Normalize a question for consistent caching:
    - Lowercase
    - Remove leading numbering
    - Collapse internal whitespace
    - Remove trailing punctuation (.?!)
    """
    s = text.lower().strip()
    s = re.sub(r'^\d+[\.\)]\s*', '', s)  # remove "1. " or "2) "
    s = re.sub(r'\s+', ' ', s)           # collapse spaces
    s = re.sub(r'[.?!]+$', '', s)        # remove trailing punctuation
    return s

def split_questions(prompt: str) -> list[str]:
    """
    Split prompt into individual questions.
    Each question ends at a newline or a '?' mark.
    Ignores lines like "Answer all of the following:"
    """
    ignore_phrases = [
        r'answer all of the following',
        r'please answer the following',
        r'the following questions'
    ]
    
    lines = [line.strip() for line in prompt.split("\n") if line.strip()]
    questions = []
    for line in lines:
        # Skip lines matching ignore phrases
        if any(re.search(pattern, line, re.IGNORECASE) for pattern in ignore_phrases):
            continue

        # Split line if it contains multiple '?' questions
        sub_qs = re.split(r'(?<=\?)', line)  # keep '?'
        for q in sub_qs:
            q_clean = q.strip()
            if q_clean:
                questions.append(q_clean)
    return questions

def classify_query(question: str) -> str:
    """
    Decide which backend to use: 'db', 'docs', or 'both'
    """
    q = question.lower()

    # Keywords that usually mean database/numeric lookup
    db_keywords = [
        "total", "sum", "average", "count",
        "table", "row", "amount", "sales", "revenue", "year"
    ]
    # Keywords for pure document QA / summaries
    doc_keywords = [
        "explain", "summarize", "describe", "policy", "guide",
        "what is", "who is", "when was"
    ]

    if any(k in q for k in db_keywords):
        return "db"
    if any(k in q for k in doc_keywords):
        return "docs"
    return "both"     # fallback if uncertain

async def cached_multi_question(agent,db_tool, prompt: str, cache_path: str = "./chroma_cache" ) -> str:
    """
    For a multi-question prompt:
      1. Split into individual questions.
      2. Check cache for each.
      3. Route each uncached question to the right tool (db or docs).
      4. Store and return combined answers.
    """
    client = PersistentClient(path=cache_path)
    cache_collection = client.get_or_create_collection("qa_cache")

    questions = split_questions(prompt)
    answers, missing = [], []

    # Check cache
    for q in questions:
        q_norm = canonical_key(q)
        q_hash = hashlib.sha1(q_norm.encode()).hexdigest()

        t0 = time.perf_counter()
        hit = cache_collection.get(where={"id": q_hash})
        '''print(f"Question: {repr(q)}")
        print(f"Normalized: {repr(q_norm)}")
        print(f"Hash: {q_hash}")
        print(f"Documents found: {hit['documents']}")
        print("Chroma lookup:", time.perf_counter() - t0)'''

        if hit["documents"]:
            answers.append((q, hit["documents"][0]))
            continue
        #else:
            #missing.append(q)

        # 2. Route to the correct tool
        route = classify_query(q)
        #print(f"#### question:{q}:###### route:{route}:################")
        if route == "db":
            db_result = db_tool(q)
            if db_result != 'Nil':
                prompt = f"""
                User question: {q}
                Database answer: {db_result}

                Write a concise natural-language sentence that answers the question using the database answer.
                """
                # call your existing LLM (e.g., Mistral or the same agent)
                resp = await agent._get_response([ChatMessage(role="user", content=prompt)])
                # Depending on your agent wrapper:
                if hasattr(resp, "response"):
                    final_db_result = resp.response
                else:
                    final_db_result = resp.message.content
            answers.append((q, final_db_result))
            q_norm = canonical_key(q)
            q_hash = hashlib.sha1(q_norm.encode()).hexdigest()
            cache_collection.add(
                ids=[q_hash],
                documents=[final_db_result],
                metadatas=[{"question": q_norm, "id": q_hash}]
            )
        elif route == "docs":
            missing.append(q) # Combine all missing questions related to document
        else:  # both: call each and merge
            #Answer from document
            chat_resp = await agent._get_response([ChatMessage(role="user", content=q)])
            # Extract text
            if hasattr(chat_resp, "response") and isinstance(chat_resp.response, str):
                doc_result = chat_resp.response
            elif hasattr(chat_resp, "message") and hasattr(chat_resp.message, "content"):
                doc_result = chat_resp.message.content
            else:
                raise TypeError(f"Cannot find text in ChatResponse; available attrs: {dir(chat_resp)}")

            if not isinstance(doc_result, str):
                raise TypeError(f"Unexpected response type: {type(chat_resp)}")
            
            # Answer from db
            db_result = db_tool(q)

            # Combine both answers and append to answers.
            hybrid_result = f"Document info:\n{doc_result}\n\nDatabase info:\n{db_result}"
            answers.append((q, hybrid_result))
            # add to cache
            q_norm = canonical_key(q)
            q_hash = hashlib.sha1(q_norm.encode()).hexdigest()
            cache_collection.add(
                ids=[q_hash],
                documents=[hybrid_result],
                metadatas=[{"question": q_norm, "id": q_hash}]
            )

        # Call LLM only for missing questions
        if missing:
            missing_prompts = "\n".join(missing)
            chat_resp = await agent._get_response([ChatMessage(role="user", content=missing_prompts)])

            # Extract text
            if hasattr(chat_resp, "response") and isinstance(chat_resp.response, str):
                resp_text = chat_resp.response
            elif hasattr(chat_resp, "message") and hasattr(chat_resp.message, "content"):
                resp_text = chat_resp.message.content
            else:
                raise TypeError(f"Cannot find text in ChatResponse; available attrs: {dir(chat_resp)}")

            if not isinstance(resp_text, str):
                raise TypeError(f"Unexpected response type: {type(chat_resp)}")

            # Split LLM output lines
            llm_lines = [line.strip() for line in resp_text.split("\n") if line.strip()]

            # Store missing answers in cache
            for q, a in zip(missing, llm_lines):
                answers.append((q, a))
                q_norm = canonical_key(q)
                q_hash = hashlib.sha1(q_norm.encode()).hexdigest()
                cache_collection.add(
                    ids=[q_hash],
                    documents=[a],
                    metadatas=[{"question": q_norm, "id": q_hash}]
                )

                # Immediate verification
                #post_check = cache_collection.get(where={"id": q_hash})
                #print(f"Post-add verification for {q_hash}: {post_check['documents']}")

    # Assemble final answer string
    final_answers = [f"{q}\n{a}" for i, (q, a) in enumerate(answers)]
    return "\n\n".join(final_answers)





