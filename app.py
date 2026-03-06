import streamlit as st
import os
import tempfile
import pandas as pd
import asyncio
import json
import plotly.express as px
from dotenv import load_dotenv
from db_utils import init_db, get_connection
from ingest import process_excel
from retrieval_agent import create_retrieval_runner
from google.genai import types

# Page Config
st.set_page_config(
    page_title="Financial Data Extraction Agent",
    page_icon="📊",
    layout="wide"
)

# Load Environment
load_dotenv(override=True)
DB_URL = os.getenv("DATABASE_URL")
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")

# Debug connection (masked password)
if DB_URL:
    db_info = DB_URL.split("@")[-1] if "@" in DB_URL else DB_URL
    print(f"DEBUG: Connecting to {db_info}")

if not DB_URL:
    st.error("DATABASE_URL not found in .env file.")
    st.stop()

# Initialize DB Schema
if 'db_initialized' not in st.session_state:
    try:
        init_db(DB_URL)
        st.session_state.db_initialized = True
    except Exception as e:
        st.error(f"Failed to initialize database: {e}")

# Sidebar
st.sidebar.title("🚀 ADK Financial Agent")
st.sidebar.markdown("---")

# Ingestion Section
st.sidebar.header("📁 Ingest Data")
uploaded_files = st.sidebar.file_uploader("Upload Excel Files", type=["xlsx"], accept_multiple_files=True)

if st.sidebar.button("Process Files", type="primary"):
    if uploaded_files:
        progress_bar = st.sidebar.progress(0)
        for i, uploaded_file in enumerate(uploaded_files):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name
            
            try:
                with st.sidebar.status(f"Processing {uploaded_file.name}...", expanded=False):
                    process_excel(tmp_path, DB_URL, OPENROUTER_KEY)
                st.sidebar.success(f"✅ {uploaded_file.name} ingested.")
            except Exception as e:
                st.sidebar.error(f"❌ {uploaded_file.name}: {e}")
            finally:
                os.remove(tmp_path)
            
            progress_bar.progress((i + 1) / len(uploaded_files))
        st.sidebar.info("All files processed!")
        st.rerun()
    else:
        st.sidebar.warning("Please upload at least one file.")

# Danger Zone
st.sidebar.markdown("---")
st.sidebar.header("⚠️ Danger Zone")
if st.sidebar.button("🗑️ Wipe Database", type="secondary"):
    conn = get_connection(DB_URL)
    try:
        with conn.cursor() as cur:
            # Get all sheet tables
            cur.execute("SELECT table_name FROM sheets_metadata")
            tables = cur.fetchall()
            for (table,) in tables:
                cur.execute(f"DROP TABLE IF EXISTS {table}")
            
            # Wipe metadata
            cur.execute("TRUNCATE TABLE sheets_metadata CASCADE")
            cur.execute("TRUNCATE TABLE files_metadata CASCADE")
            conn.commit()
            st.sidebar.success("Database wiped!")
            st.rerun()
    except Exception as e:
        st.error(f"Wipe failed: {e}")
    finally:
        conn.close()

# Main UI
st.title("📊 Financial Data Extraction")
st.markdown("A robust, AI-powered system for analyzing complex financial Excel data.")

tab_explore, tab_chat = st.tabs(["🔍 Explore Data", "💬 Ask Your Data"])

with tab_explore:
    st.subheader("📁 Ingested Files & Sheets")
    conn = get_connection(DB_URL)
    try:
        # Load files and sheets
        files_df = pd.read_sql("SELECT file_id, file_name, uploaded_at, num_sheets, summary FROM files_metadata ORDER BY uploaded_at DESC", conn)
        
        if files_df.empty:
            st.info("No data ingested yet. Upload Excel files from the sidebar.")
        else:
            for _, file_row in files_df.iterrows():
                with st.expander(f"📁 {file_row['file_name']} (Uploaded: {file_row['uploaded_at'].strftime('%Y-%m-%d %H:%M')})"):
                    st.write(f"**Summary:** {file_row['summary']}")
                    
                    sheets_df = pd.read_sql(f"SELECT sheet_name, table_name, num_rows, category, summary FROM sheets_metadata WHERE file_id = '{file_row['file_id']}'", conn)
                    for _, sheet_row in sheets_df.iterrows():
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            st.write(f"**{sheet_row['sheet_name']}**")
                            st.caption(f"[{sheet_row['category']}]")
                            st.write(f"{sheet_row['num_rows']} rows")
                        with col2:
                            st.write(sheet_row['summary'])
                            if st.button(f"View {sheet_row['sheet_name']} Data", key=sheet_row['table_name']):
                                data_df = pd.read_sql(f"SELECT * FROM {sheet_row['table_name']} LIMIT 10", conn)
                                st.dataframe(data_df)
    finally:
        conn.close()

with tab_chat:
    st.subheader("🤖 Chat with Your Data")
    st.markdown("Ask natural language questions like *'What was the total revenue in 2024?'*")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    if 'runner' not in st.session_state:
        st.session_state.runner = create_retrieval_runner(DB_URL, OPENROUTER_KEY)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            response_placeholder = st.empty()
            
            try:
                runner = st.session_state.runner
                
                async def run_chat():
                    captured_response = ""
                    user_id = "default_user"
                    session_id = "default_session"
                    new_msg = types.Content(parts=[types.Part(text=prompt)])
                    
                    async for event in runner.run_async(
                        user_id=user_id,
                        session_id=session_id,
                        new_message=new_msg
                    ):
                        if event.content and event.content.parts:
                            for part in event.content.parts:
                                if part.text:
                                    captured_response += part.text
                                    # Filter out chart_spec from streaming preview
                                    display_text = captured_response
                                    if "```chart_spec" in display_text:
                                        display_text = display_text.split("```chart_spec")[0]
                                    response_placeholder.markdown(display_text + "▌")
                    return captured_response
                
                full_response = asyncio.run(run_chat())
                
                # Final rendering logic
                if "```chart_spec" in full_response:
                    main_parts = full_response.split("```chart_spec")
                    main_text = main_parts[0]
                    spec_part = main_parts[1].split("```")[0].strip()
                    tail_text = main_parts[1].split("```")[-1] if "```" in main_parts[1] else ""
                    
                    response_placeholder.markdown(main_text)
                    
                    try:
                        spec = json.loads(spec_json if 'spec_json' in locals() else spec_part)
                        if spec.get("show_chart"):
                            chart_type = spec.get("chart_type")
                            x = spec.get("x_axis")
                            y = spec.get("y_axis")
                            data = spec.get("data") # We'll ensure agent includes this
                            
                            if data:
                                df_plot = pd.DataFrame(data)
                                if chart_type == "bar":
                                    fig = px.bar(df_plot, x=x, y=y, title=spec.get("reason"))
                                elif chart_type == "line":
                                    fig = px.line(df_plot, x=x, y=y, title=spec.get("reason"))
                                elif chart_type == "pie":
                                    fig = px.pie(df_plot, names=x, values=y, title=spec.get("reason"))
                                else:
                                    fig = None
                                
                                if fig:
                                    st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.caption(f"💡 Visualization logic: {spec.get('reason')}")
                    except Exception as e:
                        # Fallback to showing everything if parsing fails
                        st.error(f"Visualization error: {e}")
                    
                    if tail_text.strip():
                        st.markdown(tail_text)
                else:
                    response_placeholder.markdown(full_response)
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except Exception as e:
                st.error(f"Agent error: {e}")
