# 🎓 Smart Institutional Search Router & RAG

Smart Institutional Search Router is an advanced, enterprise-ready local Retrieval-Augmented Generation (RAG) architecture built using **Python**, **Streamlit**, **ChromaDB**, and **Ollama**. Unlike basic linear RAG systems, this application implements **Multi-Document Routing** and **Metadata Filtering** to restrict semantic vector space searches dynamically based on institutional departments (e.g., Academics vs. Finance), drastically improving retrieval precision and preventing context dilution.

---

## 🚀 Key Architectural Upgrades

*   **Semantic Routing Engine:** Introduces metadata-guided search operations, narrowing vector comparisons strictly to chosen segments (e.g., matching a financial inquiry only against financial documents).
*   **100% On-Premises privacy:** Zero remote APIs are accessed. Vector generation (`SentenceTransformers`), database management (`ChromaDB`), and final analytical inference (`Llama 3`) execute locally.
*   **Dual-Column Interactive Web Dashboard:** Constructed via Streamlit to handle administrative routing properties side-by-side with the production generation chat loop.

---

## 🛠️ Technical Specifications

*   **UI Framework:** [Streamlit](https://streamlit.io/) (Configured in responsive wide layout)
*   **Vector Engine:** [ChromaDB](https://www.trychroma.com/) 
*   **Representation Model:** `all-MiniLM-L6-v2` via [Sentence-Transformers](https://sbert.net/) (Dense embedding calculations mapped to local execution pipelines)
*   **Generative AI Foundation:** [Ollama](https://ollama.com/) hosting `Llama 3`

---

## ⚙️ Initial Configuration

### 1. Launch the Ollama Background Service
Ensure you have downloaded Ollama and pulled down the base model by executing this command in your main operating system terminal:
```bash
ollama run llama3

```

*(You can shut down the interactive terminal shell once it completes; the background service endpoint will remain active at `http://localhost:11434`)*.

### 2. Setup Project Folder & Codebase

Create a dedicated project directory on your computer, navigate inside, and create your application file:

```bash
mkdir SmartUniversity_RAG
cd SmartUniversity_RAG
# Save the provided implementation script into this folder as 'app.py'

```

### 3. Deploy Dependency Packages

Verify you have the following required ecosystem packages configured inside your running workspace environment:

```bash
pip install streamlit chromadb sentence-transformers requests

```

---

## 🏃 Execution Manual

Execute the main application pipeline from your shell terminal inside the application directory:

```bash
streamlit run app.py

```

Open `http://localhost:8501` inside your web browser interface to interact with the dashboard.

---

## 📖 System Operational Workflow

1. **Intake & Metadata Assignment:** Data arrays representing diverse domain sectors are vector-encoded and explicitly loaded into ChromaDB matched with corresponding dictionary attributes (`metadatas=[{"category": "Academics"}]`).
2. **Dynamic Query Routing:** When an administrator interacts with the UI drop-down menu selection, logical constraints are injected into the vector query handler using the query parameter structure (`where={"category": category_filter}`).
3. **Targeted Vector Comparison:** ChromaDB bypasses all non-matching document nodes completely, isolating calculation passes strictly to high-relevance domain targets.
4. **Context-Constrained Output Generation:** The filtered target paragraphs are packed into rigid system operational prompts and evaluated locally inside your local hardware environment using Llama 3.
