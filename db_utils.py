import os
import re
import psycopg2
from psycopg2 import sql
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def normalize_name(name):
    """
    Normalize string to be used as table or column name.
    Ensures valid PostgreSQL identifiers.
    """
    if not name:
        return "unnamed"
    
    name = str(name).lower()
    name = re.sub(r'[^a-z0-9]', '_', name)
    name = re.sub(r'_+', '_', name)
    name = name.strip('_')
    
    if not name:
        return "unnamed"
        
    # Ensure it starts with a letter or underscore
    if name[0].isdigit():
        name = f"_{name}"
        
    # Check for reserved keywords
    reserved = {'order', 'user', 'group', 'table', 'limit', 'offset', 'select', 'where', 'from', 'create', 'insert', 'update', 'delete', 'drop', 'alter', 'primary', 'key', 'references'}
    if name in reserved:
        name = f"_{name}"
    
    return name

def get_connection(db_url):
    """Connect to the Postgres database."""
    try:
        conn = psycopg2.connect(db_url)
        return conn
    except Exception as e:
        logging.error(f"Failed to connect to database: {e}")
        raise

def init_db(db_url):
    """Create the required metadata tables and extensions."""
    conn = None
    try:
        conn = get_connection(db_url)
        with conn.cursor() as cur:
            # Enable pgvector if not already enabled
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # Files metadata
            cur.execute("""
                CREATE TABLE IF NOT EXISTS files_metadata (
                    file_id UUID PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    uploaded_at TIMESTAMP DEFAULT NOW(),
                    num_sheets INTEGER,
                    summary TEXT,
                    keywords TEXT,
                    summary_embedding vector(3072),
                    keywords_embedding vector(3072)
                )
            """)
            
            # Sheets metadata
            cur.execute("""
                CREATE TABLE IF NOT EXISTS sheets_metadata (
                    sheet_id UUID PRIMARY KEY,
                    file_id UUID REFERENCES files_metadata(file_id) ON DELETE CASCADE,
                    sheet_name TEXT NOT NULL,
                    table_name TEXT NOT NULL,
                    num_rows INTEGER,
                    num_columns INTEGER,
                    category TEXT,
                    summary TEXT,
                    keywords TEXT,
                    summary_embedding vector(3072),
                    keywords_embedding vector(3072),
                    columns_metadata JSONB
                )
            """)
            
            conn.commit()
            logging.info("Metadata tables and extensions verified.")
    except Exception as e:
        if conn:
            conn.rollback()
        logging.error(f"Error initializing database: {e}")
        raise
    finally:
        if conn:
            conn.close()
