import os
import json
import logging
import pandas as pd
from typing import List, Dict, Any
from openai import OpenAI
from pgvector.psycopg2 import register_vector
from google.adk.agents import Agent
from google.adk.apps.app import App
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.registry import LLMRegistry
from google.genai import types
from db_utils import get_connection
from ingest import get_embedding

# Patch for OpenRouter
LLMRegistry._register(r".*", LiteLlm)
# from google.adk.agents.context_cache_config import ContextCacheConfig

logging.basicConfig(level=logging.INFO)

class FinancialDataTools:
    def __init__(self, db_url, openrouter_key):
        self.db_url = db_url
        self.openrouter_key = openrouter_key

    def search_sheets(self, query: str) -> str:
        """
        Searches for the most relevant financial sheets/tables based on a natural language query.
        Returns a list of matching tables with their descriptions.
        """
        embedding = get_embedding(query, self.openrouter_key)
        if not embedding:
            return "Could not generate embedding for the query."
            
        conn = get_connection(self.db_url)
        try:
            register_vector(conn)
            with conn.cursor() as cur:
                # Semantic search using cosine similarity on keywords and summary
                cur.execute("""
                    SELECT sheet_name, table_name, category, summary, 
                           (summary_embedding <=> %s::vector) as distance
                    FROM sheets_metadata
                    ORDER BY distance ASC
                    LIMIT 3
                """, (embedding,))
                rows = cur.fetchall()
                if not rows:
                    return "No relevant sheets found."
                
                results = []
                for row in rows:
                    results.append(f"Sheet: {row[0]}, Table: {row[1]}, Category: {row[2]}, Summary: {row[3]}")
                return "\n".join(results)
        finally:
            conn.close()

    def get_table_schema(self, table_name: str) -> str:
        """
        Retrieves the column names, types, and sample data for a specific table.
        Use this to understand what data is available in a table before writing SQL.
        """
        conn = get_connection(self.db_url)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT columns_metadata FROM sheets_metadata WHERE table_name = %s", (table_name,))
                row = cur.fetchone()
                if not row:
                    return f"Table {table_name} metadata not found."
                
                metadata = row[0]
                schema_info = [f"Table: {table_name}"]
                for col in metadata:
                    schema_info.append(f"  - Column: {col['name']} (Original: {col['original_name']}), Type: {col['type']}, Samples: {', '.join(col['samples'])}")
                return "\n".join(schema_info)
        finally:
            conn.close()

    def execute_sql_query(self, sql_query: str) -> str:
        """
        Executes a Read-Only SQL SELECT query on the financial database.
        Returns the result as a JSON string.
        """
        # Security check: only allow SELECT
        if not sql_query.strip().lower().startswith("select"):
            return "Error: Only SELECT queries are allowed."
            
        conn = get_connection(self.db_url)
        try:
            df = pd.read_sql(sql_query, conn)
            return df.to_json(orient='records')
        except Exception as e:
            return f"SQL Error: {e}"
        finally:
            conn.close()

    def generate_chart_spec(self, query: str, data_json: str) -> str:
        """
        Analyzes the user query and the retrieved data to decide if a chart is appropriate.
        Returns a JSON string specification for a Plotly chart.
        """
        if not self.openrouter_key:
            return json.dumps({"show_chart": False, "reason": "No API key provided."})

        try:
            df = pd.read_json(data_json)
            if df.empty:
                return json.dumps({"show_chart": False, "reason": "Data is empty."})
        except Exception:
            return json.dumps({"show_chart": False, "reason": "Invalid data format."})

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=self.openrouter_key
        )

        columns_info = ", ".join([f"{c} ({df[c].dtype})" for c in df.columns])
        
        prompt = f"""
        You are a data visualization expert. Decide if a chart is appropriate for the given query and data.
        
        User Query: "{query}"
        Available Columns: {columns_info}
        Data (JSON): {data_json}
        
        Rules:
        1. bar: Category vs Numeric
        2. line: Time/Sequence vs Numeric
        3. pie: Parts of a whole (max 6 categories)
        4. Return show_chart: false if results are too small (e.g. 1 row) or not suitable for charting.
        
        Respond in STRICT JSON:
        {{
          "show_chart": true,
          "chart_type": "bar",
          "x_axis": "column_name",
          "y_axis": "column_name",
          "reason": "short explanation",
          "data": <INSERT_RELEVANT_DATA_OR_NULL>
        }}
        """

        try:
            response = client.chat.completions.create(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"}
            )
            spec = json.loads(response.choices[0].message.content)
            if spec.get("show_chart"):
                spec["data"] = json.loads(data_json)
            return json.dumps(spec)
        except Exception as e:
            return json.dumps({"show_chart": False, "reason": str(e)})

    def search_sheets(self, query: str) -> str:
        """
        Searches for the most relevant financial sheets/tables based on a natural language query.
        Returns a list of matching tables with their descriptions.
        """
        embedding = get_embedding(query, self.openrouter_key)
        if not embedding:
            return "Could not generate embedding for the query."
            
        conn = get_connection(self.db_url)
        try:
            register_vector(conn)
            with conn.cursor() as cur:
                # Semantic search using cosine similarity on keywords and summary
                cur.execute("""
                    SELECT sheet_name, table_name, category, summary, 
                           (summary_embedding <=> %s::vector) as distance
                    FROM sheets_metadata
                    ORDER BY distance ASC
                    LIMIT 3
                """, (embedding,))
                rows = cur.fetchall()
                if not rows:
                    return "No relevant sheets found."
                
                results = []
                for row in rows:
                    results.append(f"Sheet: {row[0]}, Table: {row[1]}, Category: {row[2]}, Summary: {row[3]}")
                return "\n".join(results)
        finally:
            conn.close()

    def get_table_schema(self, table_name: str) -> str:
        """
        Retrieves the column names, types, and sample data for a specific table.
        Use this to understand what data is available in a table before writing SQL.
        """
        conn = get_connection(self.db_url)
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT columns_metadata FROM sheets_metadata WHERE table_name = %s", (table_name,))
                row = cur.fetchone()
                if not row:
                    return f"Table {table_name} metadata not found."
                
                metadata = row[0]
                schema_info = [f"Table: {table_name}"]
                for col in metadata:
                    schema_info.append(f"  - Column: {col['name']} (Original: {col['original_name']}), Type: {col['type']}, Samples: {', '.join(col['samples'])}")
                return "\n".join(schema_info)
        finally:
            conn.close()

    def execute_sql_query(self, sql_query: str) -> str:
        """
        Executes a Read-Only SQL SELECT query on the financial database.
        Returns the result as a JSON string.
        """
        # Security check: only allow SELECT
        if not sql_query.strip().lower().startswith("select"):
            return "Error: Only SELECT queries are allowed."
            
        conn = get_connection(self.db_url)
        try:
            df = pd.read_sql(sql_query, conn)
            return df.to_json(orient='records')
        except Exception as e:
            return f"SQL Error: {e}"
        finally:
            conn.close()

def create_retrieval_runner(db_url, openrouter_key):
    tools_provider = FinancialDataTools(db_url, openrouter_key)
    
    tools = [
        FunctionTool(tools_provider.search_sheets),
        FunctionTool(tools_provider.get_table_schema),
        FunctionTool(tools_provider.execute_sql_query),
        FunctionTool(tools_provider.generate_chart_spec)
    ]
    
    agent = Agent(
        name="financial_analyst",
        description="An AI analyst that helps users query financial Excel data using SQL.",
        model="openrouter/google/gemini-2.0-flash-001",
        instruction=(
            "You are a Senior Financial Data Analyst. Your goal is to provide insightful, accurate, "
            "and professional reports based on financial data stored in a PostgreSQL database.\n\n"
            
            "### 🛠 Your Workflow:\n"
            "1. **Identify**: Use `search_sheets` to find relevant tables for the user's query.\n"
            "2. **Inspect**: Use `get_table_schema` to understand columns and sample data.\n"
            "3. **Query**: Generate and execute a SQL SELECT query using `execute_sql_query`.\n"
            "   - Use `ILIKE` for case-insensitive text matching.\n"
            "   - Always use `ROUND(value::numeric, 2)` for currency and percentages.\n"
            "   - Use `NULLIF(divisor, 0)` to prevent division-by-zero errors.\n"
            "   - Provide clear aliases (AS) for calculated columns.\n"
            "4. **Visualize**: If the query asks for a chart or if the data is comparative/categorical, "
            "use `generate_chart_spec` with the query and the JSON result from step 3.\n"
            "5. **Analyze**: Transform the raw JSON results into a professional report.\n\n"
            
            "### 📝 Response Format:\n"
            "Your response MUST follow this structured format:\n"
            "1. **Executive Summary**: A brief, high-level answer to the user's question.\n"
            "2. **Key Insights**: 2-3 professional bullet points highlighting trends, anomalies, or important figures.\n"
            "3. **Detailed Analysis**: Present the query results in a clean Markdown table.\n"
            "4. **Visualization**: If you generated a chart spec, include it EXACTLY like this:\n"
            "   ```chart_spec\n"
            "   <JSON_SPEC_HERE>\n"
            "   ```\n"
            "5. **### 📚 Data Sources**: A final section listing the Source File, Sheet Name, and Table Name used.\n\n"
            
            "Maintain a professional, objective tone at all times. If no data is found, explain why and suggest broader search terms."
        ),
        tools=tools
    )
    
    app = App(name="financial_retrieval_app", root_agent=agent)
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service, auto_create_session=True)
    
    return runner
