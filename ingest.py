import os
import pandas as pd
import uuid
import json
import logging
from openai import OpenAI
from pgvector.psycopg2 import register_vector
from db_utils import get_connection, normalize_name

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def infer_pg_type(series):
    """Infer Postgres column type from pandas Series."""
    if pd.api.types.is_bool_dtype(series):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(series):
        return "INTEGER"
    if pd.api.types.is_float_dtype(series):
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "TIMESTAMP"
    return "TEXT"

def get_ai_analysis(df, sheet_name, openrouter_key):
    """Generate category, summary, and keywords using OpenRouter."""
    if not openrouter_key:
        return {"category": "General", "summary": "No AI summary available.", "keywords": ""}
        
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=openrouter_key
    )
    
    sample_data = df.head(5).to_markdown(index=False)
    columns = ", ".join(df.columns.tolist())
    
    prompt = (
        f"Analyze the Excel sheet named '{sheet_name}'.\n"
        f"Columns: {columns}\n"
        f"Sample Data:\n{sample_data}\n\n"
        "Return a JSON object with keys: 'category' (e.g. Financial, HR), 'summary' (1-2 sentences), "
        "and 'keywords' (single comma-separated string)."
    )
    
    try:
        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "You are a professional data analyst. Output valid JSON only."},
                {"role": "user", "content": prompt}
            ]
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        logging.error(f"AI Analysis failed for {sheet_name}: {e}")
        return {"category": "Other", "summary": f"Error generating summary: {e}", "keywords": ""}

def get_embedding(text, openrouter_key):
    """Generate vector embedding using OpenRouter."""
    if not text or not openrouter_key:
        return None
        
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=openrouter_key
    )
    
    try:
        response = client.embeddings.create(
            input=text,
            model="openai/text-embedding-3-large"
        )
        return response.data[0].embedding
    except Exception as e:
        logging.error(f"Embedding failed: {e}")
        return None

def process_excel(file_path, db_url, openrouter_key):
    """Process an Excel file and ingest data into PostgreSQL."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} not found.")

    file_name = os.path.basename(file_path)
    file_id = str(uuid.uuid4())
    
    with pd.ExcelFile(file_path) as xl:
        sheet_names = xl.sheet_names
        
        conn = get_connection(db_url)
        try:
            register_vector(conn)
            
            # 1. File Level Analysis (Simplified: use first sheet as hint or generic)
            file_summary = f"Financial document containing {len(sheet_names)} sheets."
            file_keywords = "finance, data extraction"
            
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO files_metadata (file_id, file_name, num_sheets, summary, keywords) VALUES (%s, %s, %s, %s, %s)",
                    (file_id, file_name, len(sheet_names), file_summary, file_keywords)
                )
                
                for sheet_name in sheet_names:
                    df = xl.parse(sheet_name)
                    df.dropna(how='all', axis=0, inplace=True)
                    df.dropna(how='all', axis=1, inplace=True)
                    
                    if df.empty:
                        continue
                    
                    # Normalize columns
                    original_cols = df.columns.tolist()
                    normalized_cols = [normalize_name(c) for c in original_cols]
                    # Ensure uniqueness
                    seen = {}
                    final_cols = []
                    for c in normalized_cols:
                        if c in seen:
                            seen[c] += 1
                            final_cols.append(f"{c}_{seen[c]}")
                        else:
                            seen[c] = 0
                            final_cols.append(c)
                    df.columns = final_cols
                    
                    # Dynamic Table Creation
                    col_defs = []
                    col_metadata = []
                    for i, col in enumerate(df.columns):
                        pg_type = infer_pg_type(df[col])
                        col_defs.append(f"{col} {pg_type}")
                        col_metadata.append({
                            "name": col,
                            "original_name": str(original_cols[i]),
                            "type": pg_type,
                            "samples": [str(x) for x in df[col].dropna().unique().tolist()[:3]]
                        })
                    
                    table_name = f"sheet_{normalize_name(sheet_name)}_{file_id[:8]}"
                    cur.execute(f"CREATE TABLE {table_name} ({', '.join(col_defs)})")
                    
                    # Insert data
                    df_to_insert = df.where(pd.notnull(df), None)
                    placeholders = ", ".join(["%s"] * len(df.columns))
                    insert_sql = f"INSERT INTO {table_name} ({', '.join(df.columns)}) VALUES ({placeholders})"
                    cur.executemany(insert_sql, df_to_insert.values.tolist())
                    
                    # AI Enrichment
                    analysis = get_ai_analysis(df, sheet_name, openrouter_key)
                    summary_embedding = get_embedding(analysis.get('summary', ''), openrouter_key)
                    keywords_embedding = get_embedding(analysis.get('keywords', ''), openrouter_key)
                    
                    sheet_id = str(uuid.uuid4())
                    cur.execute("""
                        INSERT INTO sheets_metadata 
                        (sheet_id, file_id, sheet_name, table_name, num_rows, num_columns, category, summary, keywords, summary_embedding, keywords_embedding, columns_metadata)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """, (
                        sheet_id, file_id, sheet_name, table_name, len(df), len(df.columns),
                        analysis.get('category'), analysis.get('summary'), analysis.get('keywords'),
                        summary_embedding, keywords_embedding, json.dumps(col_metadata)
                    ))
                
                conn.commit()
                logging.info(f"Successfully processed file: {file_name}")
                return "SUCCESS"
                
        except Exception as e:
            conn.rollback()
            logging.error(f"Error processing file {file_name}: {e}")
            raise
        finally:
            conn.close()

