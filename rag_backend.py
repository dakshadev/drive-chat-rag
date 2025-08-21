import os
import pickle
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv

# Google Drive Imports (UPDATED for Service Account)
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import io

# LangChain Imports
from langchain_community.document_loaders import TextLoader, PyPDFLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA

# --- Configuration ---
load_dotenv()
app = Flask(__name__)
CORS(app)

# --- Constants ---
VECTOR_STORE_PATH = "faiss_index"
DOCUMENTS_DIR = "temp_docs"
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
# This is the path where Render will place our secret file
CREDENTIALS_PATH = "/etc/secrets/credentials.json" 

# --- Initialization ---
os.makedirs(DOCUMENTS_DIR, exist_ok=True)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

llm = ChatOpenAI(
    model="mistralai/mistral-7b-instruct:free",
    openai_api_key=os.getenv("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"),
    openai_api_base="https://openrouter.ai/api/v1",
    headers={"HTTP-Referer": "http://localhost", "X-Title": "Google Drive RAG"},
)

# --- Google Drive Authentication (NEW and IMPROVED) ---
def get_drive_service():
    """Authenticates using a service account and returns a Google Drive service object."""
    try:
        creds = service_account.Credentials.from_service_account_file(
            CREDENTIALS_PATH, scopes=SCOPES
        )
        return build("drive", "v3", credentials=creds)
    except FileNotFoundError:
        print(f"ERROR: Service account key file not found at {CREDENTIALS_PATH}. Make sure you have set up the secret file in Render.")
        return None
    except Exception as e:
        print(f"An error occurred during authentication: {e}")
        return None


# --- Document Processing (No changes here) ---
def get_loader(file_path):
    _, extension = os.path.splitext(file_path)
    if extension.lower() == ".pdf":
        return PyPDFLoader(file_path)
    elif extension.lower() in [".doc", ".docx"]:
        return Docx2txtLoader(file_path)
    return TextLoader(file_path)

# --- API Endpoints (No changes here) ---
@app.route("/")
def index():
    return "RAG Backend is running!"

@app.route("/upload", methods=["POST"])
def upload_and_index():
    data = request.get_json()
    file_id = data.get("file_id")
    file_name = data.get("file_name")

    if not file_id or not file_name:
        return jsonify({"status": "error", "message": "File ID and name are required"}), 400

    try:
        service = get_drive_service()
        if not service:
             return jsonify({"status": "error", "message": "Could not authenticate with Google Drive. Check server logs."}), 500

        request_file = service.files().get_media(fileId=file_id)
        file_path = os.path.join(DOCUMENTS_DIR, file_name)
        
        with io.FileIO(file_path, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request_file)
            done = False
            while not done:
                status, done = downloader.next_chunk()

        loader = get_loader(file_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        docs = text_splitter.split_documents(documents)

        if os.path.exists(VECTOR_STORE_PATH):
            db = FAISS.load_local(VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True)
            db.add_documents(docs)
        else:
            db = FAISS.from_documents(docs, embeddings)
        
        db.save_local(VECTOR_STORE_PATH)
        os.remove(file_path)
        return jsonify({"status": "success", "message": f"File '{file_name}' indexed."})

    except Exception as e:
        print(f"Error during upload/indexing: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/query", methods=["POST"])
def handle_query():
    data = request.get_json()
    query = data.get("query")

    if not query:
        return jsonify({"status": "error", "message": "Query is required"}), 400

    if not os.path.exists(VECTOR_STORE_PATH):
        return jsonify({"status": "success", "answer": "The document database is empty. Please upload a document first."})

    try:
        db = FAISS.load_local(VECTOR_STORE_PATH, embeddings, allow_dangerous_deserialization=True)
        retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 3})
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True
        )
        result = qa_chain({"query": query})
        answer = result.get("result", "Sorry, I couldn't find an answer.")
        return jsonify({"status": "success", "answer": answer})

    except Exception as e:
        print(f"Error during query: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500

# This part is ignored by Gunicorn, but good for local testing if needed
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
