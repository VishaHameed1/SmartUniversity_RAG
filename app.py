import streamlit as st
import requests
import chromadb
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="SmartUni RAG", page_icon="🎓", layout="wide")
st.title("🎓 Smart University Document Router & RAG")
st.write("Advance Metadata Filtering RAG Pipeline using Local Llama 3 & ChromaDB.")

# --- Initialization (Cached) ---
@st.cache_resource
def setup_advance_rag():
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    chroma_client = chromadb.Client()
    collection = chroma_client.create_collection(name="uni_knowledge_base")
    
    # Mocking real multi-document structural data with tags
    academic_docs = [
        "BSCS program requires a minimum CGPA of 2.00 for graduation. The core curriculum covers Software Engineering, Database Systems, and Artificial Intelligence.",
        "Students in their 6th semester are required to select their Final Year Project (FYP) titles and secure an advisor before the mid-term examinations."
    ]
    
    finance_docs = [
        "Tuition fees must be deposited before the 5th of every month. Late submissions incur a fine of $50 per week.",
        "Academic scholarships are granted to students maintaining a CGPA above 3.50, offering a 50% waiver on tuition fees."
    ]
    
    # Adding Academic Docs with Metadata
    ac_embeddings = embedding_model.encode(academic_docs).tolist()
    collection.add(
        documents=academic_docs,
        embeddings=ac_embeddings,
        metadatas=[{"category": "Academics"}, {"category": "Academics"}],
        ids=["ac_1", "ac_2"]
    )
    
    # Adding Finance Docs with Metadata
    fin_embeddings = embedding_model.encode(finance_docs).tolist()
    collection.add(
        documents=finance_docs,
        embeddings=fin_embeddings,
        metadatas=[{"category": "Finance"}, {"category": "Finance"}],
        ids=["fin_1", "fin_2"]
    )
    
    return embedding_model, collection

embedding_model, collection = setup_advance_rag()

# --- Custom UI Interface ---
col1, col2 = st.columns([1, 2])

with col1:
    st.header("⚙️ Search Router")
    # Yahan user select karega ke query kis database segment mein jani chahiye
    category_filter = st.selectbox("Select Department Focus:", ["All", "Academics", "Finance"])

with col2:
    st.header("💬 Ask Institutional AI")
    user_query = st.text_input("Enter your query:", placeholder="e.g., What happens if fees are late?")
    
    if user_query:
        with st.spinner("Executing routed semantic search..."):
            query_vector = embedding_model.encode([user_query]).tolist()
            
            # Applying Metadata Filter based on user selection
            if category_filter != "All":
                search_results = collection.query(
                    query_embeddings=query_vector,
                    n_results=1,
                    where={"category": category_filter} # Pure vector space search constraints
                )
            else:
                search_results = collection.query(
                    query_embeddings=query_vector,
                    n_results=1
                )
            
            if search_results['documents'][0]:
                retrieved_context = search_results['documents'][0][0]
                matched_meta = search_results['metadatas'][0][0]['category']
                
                st.info(f"📍 **Routed System Target:** {matched_meta} Department Files")
                with st.expander("👁️ View Extracted Sub-Section"):
                    st.caption(retrieved_context)
                
                # Ollama execution block
                system_instruction = (
                    "You are a university administrator AI. Answer the question strictly using the provided context. "
                    "Be formal, accurate, and direct."
                )
                
                payload = {
                    "model": "llama3",
                    "system": system_instruction,
                    "prompt": f"Context: {retrieved_context}\n\nQuestion: {user_query}",
                    "stream": False
                }
                
                try:
                    res = requests.post("http://localhost:11434/api/generate", json=payload)
                    answer = res.json().get("response", "Execution failed.")
                    st.subheader("🤖 Official Response:")
                    st.success(answer)
                except:
                    st.error("Please ensure Ollama is actively running in the background!")
            else:
                st.warning("No context found matching the designated category parameters.")