# Customer Support Email Assistant

### *Empowering Support Teams with AI-Driven Clarity and Precision.*

**Customer Support Email Assistant**, a professional-grade tool designed to streamline the handling of customer inquiries. By leveraging local Large Language Models (LLMs) and advanced Retrieval-Augmented Generation (RAG), this assistant automates the tedious parts of support—classification, summarization, and reply generation—so your team can focus on what matters: solving problems.

---

##  Key Features

- **Intelligent Classification**: Automatically categorizes emails into actionable types like 
*Shipment Delay*, *Damaged Goods*, or *Missing Carton*.

- **Concise Summarization**: Distills long, complex customer emails into a single, high-impact sentence.

- **Context-Aware Replies**: Generates personalized, professional response drafts that include customer names and tracking IDs.

**RAG-Enhanced Engine**: Uses 
**LangChain**, **FAISS**, and **Sentence-Transformers** to retrieve high-quality support examples before drafting replies.

- **Streamlit Interface**: A clean, intuitive dashboard for real-time email analysis.


## Project Architecture

The project is built with modularity and extensibility in mind:

| File | Description |
| `app.py` | The main entry point; provides the interactive Streamlit UI. |
| `email_processor.py` |The RAG-enhanced processor using local memories to inform AI replies. |
| `requirements.txt` | Dependency list for easy environment setup. |

---

## 🛠️ Getting Started

### Prerequisites
- Python 3.9+
- A stable internet connection (for the initial model download).

### Setup
1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd customer_email_assistant
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```

---

---

## 🛠️ Technology Stack

- **Model**: [Google FLAN-T5 (Base)](https://huggingface.co/google/flan-t5-base)
- **Frameworks**: Streamlit, LangChain
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Vector Store**: FAISS (Meta AI)
- **Deep Learning**: PyTorch & Transformers

---

*Developed for modern support teams who value speed without sacrificing the human touch.*
