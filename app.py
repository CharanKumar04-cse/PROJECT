"""
Flask API for the RAG Education Chatbot.
Provides endpoints for file upload, querying, and file management.
"""

import os
import uuid
import json
import logging
from datetime import datetime
from pathlib import Path

from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

import file_parser
import rag_engine

# ── Configuration ────────────────────────────────────────────────────
load_dotenv()

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "uploads")
INDEX_FOLDER = os.getenv("INDEX_FOLDER", "index_store")
METADATA_FILE = os.path.join(UPLOAD_FOLDER, "files_metadata.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(INDEX_FOLDER, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ── File Metadata Helpers ────────────────────────────────────────────
def _load_metadata() -> dict:
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def _save_metadata(metadata: dict):
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


# ── Endpoints ────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """Health check endpoint."""
    stats = rag_engine.get_stats()
    return jsonify({
        "status": "healthy",
        "indexed_files": stats["num_files"],
        "total_chunks": stats["total_chunks"],
        "supported_formats": file_parser.get_supported_extensions(),
    })


@app.route("/api/upload", methods=["POST"])
def upload_file():
    """Upload and index a file."""
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    if not file_parser.is_supported(file.filename):
        return jsonify({
            "error": f"Unsupported file format. Supported: {', '.join(file_parser.get_supported_extensions())}"
        }), 400
    
    try:
        # Save file
        filename = secure_filename(file.filename)
        file_id = str(uuid.uuid4())[:8]
        save_name = f"{file_id}_{filename}"
        file_path = os.path.join(UPLOAD_FOLDER, save_name)
        file.save(file_path)
        
        # Parse
        logger.info(f"Parsing file: {filename}")
        text = file_parser.parse_file(file_path)
        
        # Index
        num_chunks = rag_engine.add_document(text, filename, index_dir=INDEX_FOLDER)
        
        # Save metadata
        metadata = _load_metadata()
        metadata[file_id] = {
            "id": file_id,
            "original_name": filename,
            "save_name": save_name,
            "size": os.path.getsize(file_path),
            "chunks": num_chunks,
            "uploaded_at": datetime.now().isoformat(),
            "extension": Path(filename).suffix.lower(),
        }
        _save_metadata(metadata)
        
        logger.info(f"Successfully indexed '{filename}' → {num_chunks} chunks")
        
        return jsonify({
            "message": f"File '{filename}' uploaded and indexed successfully!",
            "file": metadata[file_id],
        }), 200
    
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500


@app.route("/api/query", methods=["POST"])
def query_documents():
    """Query the RAG system."""
    data = request.get_json()
    if not data or 'question' not in data:
        return jsonify({"error": "No question provided"}), 400
    
    question = data['question'].strip()
    if not question:
        return jsonify({"error": "Question cannot be empty"}), 400
    
    try:
        result = rag_engine.query(question, top_k=5)
        return jsonify({
            "answer": result["answer"],
            "sources": result["sources"],
        }), 200
    except Exception as e:
        logger.error(f"Query failed: {e}")
        return jsonify({"error": f"Query failed: {str(e)}"}), 500


@app.route("/api/files", methods=["GET"])
def list_files():
    """List all uploaded files."""
    metadata = _load_metadata()
    files = sorted(metadata.values(), key=lambda x: x.get("uploaded_at", ""), reverse=True)
    return jsonify({"files": files}), 200


@app.route("/api/files/<file_id>", methods=["DELETE"])
def delete_file(file_id):
    """Delete a file and remove from index."""
    metadata = _load_metadata()
    
    if file_id not in metadata:
        return jsonify({"error": "File not found"}), 404
    
    file_info = metadata[file_id]
    
    try:
        # Remove from index
        rag_engine.remove_document(file_info["original_name"], index_dir=INDEX_FOLDER)
        
        # Delete physical file
        file_path = os.path.join(UPLOAD_FOLDER, file_info["save_name"])
        if os.path.exists(file_path):
            os.remove(file_path)
        
        # Update metadata
        del metadata[file_id]
        _save_metadata(metadata)
        
        logger.info(f"Deleted file '{file_info['original_name']}'")
        return jsonify({"message": f"File '{file_info['original_name']}' deleted successfully"}), 200
    
    except Exception as e:
        logger.error(f"Delete failed: {e}")
        return jsonify({"error": f"Delete failed: {str(e)}"}), 500


# ── Startup ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("Loading existing index…")
    rag_engine.load_index(index_dir=INDEX_FOLDER)
    
    port = int(os.getenv("FLASK_PORT", 5000))
    logger.info(f"Starting RAG Education Chatbot API on port {port}")
    app.run(host="0.0.0.0", port=port, debug=True)
