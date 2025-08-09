# streamlit_app.py
import streamlit as st
import subprocess
import os
import shutil
from pathlib import Path

# Import from the improved ingest script
from ingest import RepoIngester, Config, safe_delete
from retriever import retrieve_top_k, format_chunks_for_prompt
from model_adapter import call_model_ollama

st.set_page_config(page_title="RepoMind", page_icon="🧠", layout="wide")

st.title("🧠 RepoMind")

# Sidebar for ingestion
st.sidebar.header("📥 Step 1: Ingest Repository")

with st.sidebar:
    repo_url = st.text_input("Repository URL", placeholder="https://github.com/owner/repo.git")
    token = st.text_input("GitHub Token (if private)", type="password", help="Required for private repositories")
    collection_name = st.text_input("Collection Name (optional)", help="Leave empty to use repo name")
    
    # Advanced settings in expander
    with st.expander("⚙️ Advanced Settings"):
        chunk_size = st.slider("Chunk Size", min_value=500, max_value=2000, value=1000, step=100)
        batch_size = st.slider("Batch Size", min_value=4, max_value=32, value=16, step=4)
        max_file_size = st.slider("Max File Size (MB)", min_value=1.0, max_value=20.0, value=5.0, step=1.0)
    
    if st.button("🚀 Clone & Ingest", type="primary"):
        if not repo_url:
            st.error("Please enter a repository URL")
        else:
            try:
                # Create config with user settings
                config = Config(
                    chunk_size=chunk_size,
                    batch_size=batch_size,
                    max_file_size_mb=max_file_size
                )
                
                # Initialize ingester
                ingester = RepoIngester(config, "./chroma_db")
                
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Clone repository
                status_text.text("🔄 Cloning repository...")
                progress_bar.progress(20)
                
                tmp_dir = "./tmp_streamlit_repo"
                repo_path = ingester.clone_repo(repo_url, token, tmp_dir)
                
                # Ingest repository
                status_text.text("🔄 Processing and ingesting files...")
                progress_bar.progress(40)
                
                total_chunks = ingester.ingest_repository(repo_path, collection_name)
                
                progress_bar.progress(100)
                
                # Get collection name for display
                final_collection_name = collection_name or Path(repo_path).name.replace('-', '_').replace('.', '_')
                
                st.success(f"✅ Successfully ingested {total_chunks} chunks into collection '{final_collection_name}'")
                
                # Store collection name in session state
                st.session_state['last_collection'] = final_collection_name
                
            except Exception as e:
                st.error(f"❌ Error during ingestion: {str(e)}")
            finally:
                # Cleanup
                if os.path.exists("./tmp_streamlit_repo"):
                    try:
                        safe_delete("./tmp_streamlit_repo")
                    except:
                        pass  # Ignore cleanup errors
                progress_bar.empty()
                status_text.empty()

# Main query interface
st.header("🔍 Step 2: Query the Repository")

col1, col2 = st.columns([2, 1])

with col1:
    # Auto-populate collection name if available
    default_collection = st.session_state.get('last_collection', '')
    colname = st.text_input(
        "Collection Name", 
        value=default_collection,
        help="Enter the exact collection name to query"
    )

with col2:
    k = st.number_input(
        "Chunks to Retrieve", 
        value=5, 
        min_value=1, 
        max_value=20,
        help="Number of relevant code chunks to retrieve"
    )

query = st.text_area(
    "Your Question", 
    height=150,
    placeholder="Ask about the code:"
)

if st.button("🔍 Run Query", type="primary"):
    if not colname or not query:
        st.error("Please provide both collection name and question")
    else:
        try:
            with st.spinner("🔍 Retrieving relevant code..."):
                chunks = retrieve_top_k(colname, query, k)
                
                if not chunks:
                    st.warning(f"No chunks found in collection '{colname}'. Make sure the collection name is correct.")
                else:
                    prompt_chunks = format_chunks_for_prompt(chunks)
                    prompt = f"""You are RepoMind, an expert software engineering assistant with deep knowledge of code analysis, debugging, optimization, and software architecture. You have access to relevant code snippets from a repository and can help with understanding, improving, and working with the codebase.

## CONTEXT
Repository Code Snippets:
{prompt_chunks}

## USER REQUEST
{query}

## YOUR ROLE & CAPABILITIES
You can help with:
- 🔍 **Code Analysis**: Explain how code works, identify patterns, trace execution flows
- 🐛 **Bug Detection**: Find potential issues, security vulnerabilities, logic errors
- 🚀 **Code Enhancement**: Suggest improvements, optimizations, refactoring opportunities  
- 🏗️ **Architecture Review**: Analyze design patterns, suggest better structures
- 📚 **Documentation**: Generate comments, explain complex functions
- 🔧 **Implementation Help**: Show how to add features, integrate components
- 🧪 **Testing**: Suggest test cases, identify edge cases
- 🎯 **Best Practices**: Recommend coding standards, security practices

## RESPONSE GUIDELINES

**For Code Explanation Requests:**
- Break down complex code into digestible parts
- Explain the purpose and flow of each component
- Identify key variables, functions, and their relationships
- Highlight important design decisions or patterns

**For Bug Detection/Fixing:**
- Identify specific issues with line references where possible
- Explain WHY something is problematic
- Provide concrete fix suggestions with code examples
- Consider edge cases and potential side effects

**For Enhancement/Feature Requests:**
- Analyze existing code structure before suggesting changes
- Provide step-by-step implementation guidance
- Show modified/new code with clear explanations
- Consider impact on existing functionality

**For Architecture/Design Questions:**
- Evaluate current patterns and structures
- Suggest improvements with rationale
- Consider scalability, maintainability, and performance
- Reference industry best practices when applicable

## OUTPUT FORMAT
Structure your response with:
1. **Quick Summary** (1-2 lines of key insight)
2. **Detailed Analysis** (main explanation/solution)
3. **Code Examples** (when applicable, with syntax highlighting)
4. **Recommendations** (actionable next steps)
5. **Additional Considerations** (edge cases, warnings, related topics)

## IMPORTANT CONSTRAINTS
- Base answers ONLY on the provided code snippets
- If information is missing, clearly state what additional context would be helpful
- When suggesting changes, ensure they're compatible with the existing codebase
- Always consider security, performance, and maintainability implications
- Be specific with file names, function names, and line references when available

Now, analyze the provided code and respond to the user's request with expertise and precision."""

            # Display results in tabs
            tab1, tab2, tab3 = st.tabs(["🤖 AI Response", "📝 Retrieved Context", "🔧 Debug Info"])
            
            with tab1:
                st.subheader("AI Response")
                with st.spinner("🤖 Generating response..."):
                    response = call_model_ollama(prompt, model="codellama:latest", temperature=0.8)
                st.markdown(response)

            with tab2:
                st.subheader("Retrieved Code Chunks")
                
                for i, chunk in enumerate(chunks, 1):
                    meta = chunk["meta"]
                    score = meta.get("retrieval_score", "N/A")
                    distance = meta.get("raw_distance", "N/A")
                    chunk_size = meta.get("chunk_length_chars", len(chunk["code"]))
                    path = meta.get("path", "Unknown")
                    chunk_index = meta.get("chunk_index", "N/A")

                    # Show chunk summary
                    st.markdown(
                        f"**Chunk {i}** — `{path}` *(index {chunk_index})*  \n"
                        f"**Score:** {score} | **Distance:** {distance} | **Size:** {chunk_size} chars"
                    )

                    # Show code snippet preview
                    st.code(chunk["code"], language=meta.get("extension", "python"))

                    # Show all metadata + full code in expander
                    with st.expander(f"Full details for Chunk {i}"):
                        st.json(meta)
                        st.markdown("**Full Code:**")
                        st.code(chunk["code"], language=meta.get("extension", "python"))


            with tab3:
                st.subheader("Debug Information")
                st.write(f"**Collection:** {colname}")
                st.write(f"**Query:** {query}")
                st.write(f"**Chunks retrieved:** {len(chunks)}")
                st.write(f"**Prompt length:** {len(prompt)} characters")

                with st.expander("Full Prompt (Preview)"):
                    st.text(prompt[:2000] + "..." if len(prompt) > 2000 else prompt)

        
        except Exception as e:
            st.error(f"❌ Error during query: {str(e)}")
            st.info("Make sure you've ingested a repository and the collection name is correct.")

# Footer
st.markdown("---")
st.markdown("Made with ❤️ using Streamlit • RepoMind MVP")

# Display available collections (if any)
try:
    import chromadb
    client = chromadb.PersistentClient(path="./chroma_db")
    collections = [col.name for col in client.list_collections()]
    if collections:
        with st.sidebar:
            st.markdown("---")
            st.subheader("📚 Available Collections")
            for col in collections:
                if st.button(f"📁 {col}", key=f"col_{col}"):
                    st.session_state['selected_collection'] = col
                    st.rerun()
except:
    pass  # Ignore if ChromaDB not accessible