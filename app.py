from flask import Flask, request, jsonify, render_template
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch
import re
from typing import List, Dict, Tuple
import json
from datetime import datetime
from collections import defaultdict
import logging
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

app = Flask(__name__)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DATA_PATH = "dataset/dataset.csv"
GAZETTEER_PATH = "gazetteer.json"

print("Loading dataset...")
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.lower()

required = ["doc_id", "sumber", "format", "versi", "tanggal_berlaku", "isi"]
missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Dataset tidak memiliki kolom: {missing}")

try:
    with open(GAZETTEER_PATH, 'r') as f:
        gazetteer = json.load(f)
    print("Gazetteer loaded successfully")
except FileNotFoundError:
    gazetteer = {}
    print("Gazetteer not found, using empty dictionary")

print("Loading local embedding model...")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# ==================== MODEL GENERATION ====================

print("Loading generation model (Flan-T5-small)...")
try:
    # Load model untuk text generation
    generation_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    generation_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
    
    # Atau gunakan pipeline yang lebih sederhana
    qa_pipeline = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        tokenizer="google/flan-t5-small",
        max_length=200,
        min_length=30,
        temperature=0.3,
        do_sample=True
    )
    
    GENERATION_ENABLED = True
    logger.info("Generation model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load generation model: {e}")
    GENERATION_ENABLED = False
    qa_pipeline = None

# ==================== FUNGSI UTILITAS ====================

def normalize_text(text: str) -> str:
    """Normalisasi teks dengan preservasi struktur"""
    text = text.lower()
    
    for canonical, aliases in gazetteer.items():
        for alias in aliases:
            pattern = r'\b' + re.escape(alias.lower()) + r'\b'
            text = re.sub(pattern, canonical, text)
    
    return text

def chunk_document_by_sections(text: str, doc_id: str) -> List[Dict]:
    """
    Chunk dokumen berdasarkan struktur: Judul, Persyaratan, Tata Cara, Catatan
    """
    chunks = []
    current_section = ""
    current_content = ""
    chunk_id = 0
    
    lines = text.split('\n')
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Deteksi section header
        if line.endswith(':'):
            # Simpan section sebelumnya
            if current_section and current_content:
                chunks.append({
                    "chunk_id": f"{doc_id}_{chunk_id}",
                    "section": current_section,
                    "text": current_content.strip(),
                    "doc_id": doc_id,
                    "chunk_index": chunk_id
                })
                chunk_id += 1
                current_content = ""
            
            current_section = line[:-1]  # Hapus tanda ':'
        else:
            current_content += line + "\n"
    
    # Simpan section terakhir
    if current_section and current_content:
        chunks.append({
            "chunk_id": f"{doc_id}_{chunk_id}",
            "section": current_section,
            "text": current_content.strip(),
            "doc_id": doc_id,
            "chunk_index": chunk_id
        })
    
    # Jika tidak ada section terdeteksi, chunk per paragraph
    if not chunks:
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        for i, para in enumerate(paragraphs):
            chunks.append({
                "chunk_id": f"{doc_id}_{i}",
                "section": "content",
                "text": para,
                "doc_id": doc_id,
                "chunk_index": i
            })
    
    return chunks

def extract_structured_info(text: str) -> Dict:
    """
    Ekstrak informasi terstruktur dari teks
    """
    info = {
        "judul": "",
        "persyaratan": [],
        "tata_cara": [],
        "catatan": [],
        "dasar_hukum": []
    }
    
    lines = text.split('\n')
    current_section = ""
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
            
        # Deteksi judul (biasanya di awal, tidak ada tanda ':')
        if not info["judul"] and ':' not in line and len(line) > 10:
            info["judul"] = line
            continue
            
        # Deteksi section
        if line.lower().startswith("persyaratan"):
            current_section = "persyaratan"
        elif line.lower().startswith("tata cara"):
            current_section = "tata_cara"
        elif line.lower().startswith("catatan"):
            current_section = "catatan"
        elif line.lower().startswith("(") and line.lower().endswith(")"):
            info["dasar_hukum"].append(line)
        elif current_section:
            # Tambahkan ke section yang sesuai
            if line.startswith("-") or line.startswith("•"):
                item = line[1:].strip()
            elif re.match(r'^\d+\.', line):
                item = re.sub(r'^\d+\.\s*', '', line)
            else:
                item = line
                
            if item:
                info[current_section].append(item)
    
    return info

def generate_with_model(context: str, question: str) -> str:
    """
    Generate jawaban menggunakan model Flan-T5
    """
    if not GENERATION_ENABLED or qa_pipeline is None:
        return None
    
    try:
        # Prompt engineering untuk model
        prompt = f"""Berdasarkan informasi berikut, jawab pertanyaan dengan jelas dan singkat.

Informasi:
{context}

Pertanyaan: {question}

Jawaban:"""
        
        # Generate answer
        result = qa_pipeline(
            prompt,
            max_length=300,
            min_length=50,
            temperature=0.5,
            do_sample=True,
            top_p=0.9,
            num_return_sequences=1
        )
        
        if result and len(result) > 0:
            generated_text = result[0]['generated_text'].strip()
            
            # Clean up the answer
            generated_text = generated_text.split("Jawaban:")[-1].strip()
            generated_text = generated_text.split("Informasi:")[0].strip()
            
            # Remove any repeated phrases
            sentences = generated_text.split('. ')
            unique_sentences = []
            for sentence in sentences:
                if sentence and sentence not in unique_sentences:
                    unique_sentences.append(sentence)
            
            return '. '.join(unique_sentences)
        
    except Exception as e:
        logger.error(f"Error in generation model: {e}")
    
    return None

def generate_hybrid_answer(question: str, relevant_chunks: List[Dict]) -> Tuple[str, str]:
    """
    Generate jawaban hybrid: model generation + rule-based fallback
    Returns: (answer, answer_type)
    answer_type: "generated", "structured", "fallback"
    """
    if not relevant_chunks:
        return "Maaf, saya tidak menemukan informasi yang cukup untuk menjawab pertanyaan Anda.", "fallback"
    
    # 1. Coba generate dengan model
    combined_context = "\n\n".join([
        f"Dokumen {chunk['doc_id']}:\n{chunk['text'][:500]}"
        for chunk in relevant_chunks[:3]  # Ambil 3 chunks teratas
    ])
    
    generated_answer = generate_with_model(combined_context, question)
    
    if generated_answer and len(generated_answer.split()) > 10:
        return generated_answer, "generated"
    
    # 2. Fallback ke structured answer
    docs_info = defaultdict(list)
    for chunk in relevant_chunks:
        docs_info[chunk['doc_id']].append(chunk)
    
    all_structured_info = []
    for doc_id, chunks in docs_info.items():
        combined_text = "\n".join([chunk['text'] for chunk in chunks])
        structured_info = extract_structured_info(combined_text)
        structured_info["doc_id"] = doc_id
        all_structured_info.append(structured_info)
    
    question_lower = question.lower()
    
    if any(word in question_lower for word in ["cara", "prosedur", "tata cara", "langkah"]):
        answer = generate_procedure_answer(all_structured_info)
        return answer, "structured"
    elif any(word in question_lower for word in ["syarat", "persyaratan", "dokumen", "berkas"]):
        answer = generate_requirements_answer(all_structured_info)
        return answer, "structured"
    else:
        answer = generate_general_answer(all_structured_info)
        return answer, "structured"

def generate_procedure_answer(structured_info_list: List[Dict]) -> str:
    """Generate jawaban untuk pertanyaan tentang tata cara/prosedur"""
    answer = "**TATA CARA / PROSEDUR:**\n\n"
    
    for info in structured_info_list:
        if info["tata_cara"]:
            if info["judul"]:
                answer += f"**{info['judul']}**\n"
            
            for i, step in enumerate(info["tata_cara"], 1):
                answer += f"{i}. {step}\n"
            
            answer += "\n"
    
    # Tambahkan persyaratan jika ada
    requirements = []
    for info in structured_info_list:
        if info["persyaratan"]:
            requirements.extend(info["persyaratan"])
    
    if requirements:
        answer += "**PERSYARATAN YANG DIPERLUKAN:**\n"
        for req in set(requirements):
            answer += f"- {req}\n"
    
    # Tambahkan dasar hukum
    laws = []
    for info in structured_info_list:
        laws.extend(info["dasar_hukum"])
    
    if laws:
        answer += "\n**DASAR HUKUM:**\n"
        for law in set(laws):
            answer += f"- {law}\n"
    
    return answer

def generate_requirements_answer(structured_info_list: List[Dict]) -> str:
    """Generate jawaban untuk pertanyaan tentang persyaratan"""
    answer = "**PERSYARATAN YANG DIPERLUKAN:**\n\n"
    
    for info in structured_info_list:
        if info["persyaratan"]:
            if info["judul"]:
                answer += f"**{info['judul']}**\n"
            
            for req in info["persyaratan"]:
                answer += f"- {req}\n"
            
            answer += "\n"
    
    # Tambahkan tata cara singkat jika ada
    procedures = []
    for info in structured_info_list:
        if info["tata_cara"]:
            procedures.extend(info["tata_cara"][:3])
    
    if procedures:
        answer += "**PROSEDUR SINGKAT:**\n"
        for i, proc in enumerate(procedures[:3], 1):
            answer += f"{i}. {proc}\n"
    
    return answer

def generate_general_answer(structured_info_list: List[Dict]) -> str:
    """Generate jawaban umum yang komprehensif"""
    answer = "**INFORMASI LENGKAP:**\n\n"
    
    for info in structured_info_list:
        if info["judul"]:
            answer += f"## {info['judul']}\n\n"
        
        if info["persyaratan"]:
            answer += "**Persyaratan:**\n"
            for req in info["persyaratan"]:
                answer += f"- {req}\n"
            answer += "\n"
        
        if info["tata_cara"]:
            answer += "**Tata Cara:**\n"
            for i, step in enumerate(info["tata_cara"], 1):
                answer += f"{i}. {step}\n"
            answer += "\n"
        
        if info["catatan"]:
            answer += "**Catatan Penting:**\n"
            for note in info["catatan"]:
                answer += f"- {note}\n"
            answer += "\n"
        
        if info["dasar_hukum"]:
            answer += "**Dasar Hukum:**\n"
            for law in info["dasar_hukum"]:
                answer += f"- {law}\n"
        
        answer += "---\n\n"
    
    return answer

# ==================== CONFIDENCE SCORING ====================

def calculate_confidence_score(top_scores: List[float], answer_type: str) -> float:
    """
    Hitung confidence score untuk jawaban
    """
    if not top_scores:
        return 0.0
    
    # Base score dari embedding similarity
    base_score = sum(top_scores[:3]) / len(top_scores[:3])
    
    # Adjust berdasarkan answer type
    if answer_type == "generated":
        # Model generation lebih diutamakan jika confidence tinggi
        confidence = min(base_score * 1.2, 1.0)
    elif answer_type == "structured":
        confidence = base_score
    else:
        confidence = base_score * 0.8
    
    return round(confidence, 3)

# ==================== PREPROCESSING ====================

print("Processing documents into structured chunks...")
all_chunks = []
chunk_metadata = {}

for _, row in df.iterrows():
    chunks = chunk_document_by_sections(row['isi'], row['doc_id'])
    all_chunks.extend(chunks)
    
    for chunk in chunks:
        chunk_metadata[chunk['chunk_id']] = {
            'doc_id': row['doc_id'],
            'sumber': row['sumber'],
            'tanggal_berlaku': row['tanggal_berlaku'],
            'versi': row['versi'],
            'format': row['format'],
            'full_text': row['isi']
        }

print(f"Total chunks created: {len(all_chunks)}")

# Encode chunks
chunk_texts = [chunk['text'] for chunk in all_chunks]
print("Encoding chunks...")
corpus_embeddings = model.encode(chunk_texts, batch_size=16, convert_to_tensor=True)

# ==================== ROUTES DIPERBAIKI ====================

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    start_time = datetime.now()
    user_question = request.form.get("question", "").strip()
    
    if not user_question:
        return jsonify({"error": "Pertanyaan kosong."})
    
    normalized_question = normalize_text(user_question)
    question_embedding = model.encode(normalized_question, convert_to_tensor=True)
    scores = util.cos_sim(question_embedding, corpus_embeddings)[0]
    
    # Ambil chunks yang relevan
    top_k = 10
    top_results = torch.topk(scores, k=min(top_k, len(scores)))
    
    relevant_chunks = []
    citations = []
    top_scores = []
    
    for score, idx in zip(top_results.values, top_results.indices):
        chunk_idx = int(idx)
        chunk = all_chunks[chunk_idx]
        metadata = chunk_metadata[chunk['chunk_id']]
        
        score_val = float(score)
        top_scores.append(score_val)
        
        if score_val > 0.25:  # Lower threshold untuk lebih banyak context
            relevant_chunks.append({
                **chunk,
                "score": score_val,
                "metadata": metadata
            })
            
            citations.append({
                "score": score_val,
                "chunk_id": chunk['chunk_id'],
                "section": chunk.get('section', 'content'),
                "doc_id": metadata['doc_id'],
                "sumber": metadata['sumber'],
                "tanggal_berlaku": metadata['tanggal_berlaku'],
                "text": chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text']
            })
    
    # Generate hybrid answer
    answer, answer_type = generate_hybrid_answer(user_question, relevant_chunks)
    
    # Calculate confidence
    confidence = calculate_confidence_score(top_scores[:3], answer_type)
    
    # Jika confidence rendah, tambahkan disclaimer
    if confidence < 0.4:
        disclaimer = "\n\n⚠️ **Catatan:** Jawaban ini memiliki tingkat kepercayaan rendah. Disarankan untuk memverifikasi dengan sumber resmi."
        answer += disclaimer
    
    latency = (datetime.now() - start_time).total_seconds() * 1000
    
    # Logging
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "question": user_question,
        "answer_type": answer_type,
        "confidence": confidence,
        "answer_length": len(answer),
        "num_citations": len(citations),
        "latency_ms": round(latency, 2)
    }
    logger.info(f"Query processed: {json.dumps(log_entry, ensure_ascii=False)}")
    
    return jsonify({
        "question": user_question,
        "answer": answer,
        "answer_type": answer_type,
        "confidence": confidence,
        "citations": citations[:5],
        "num_sources": len(set([c['doc_id'] for c in citations])),
        "latency_ms": round(latency, 2),
        "generation_enabled": GENERATION_ENABLED
    })

@app.route("/rag", methods=["POST"])
def rag_endpoint():
    """
    Endpoint khusus RAG dengan lebih banyak kontrol
    """
    data = request.get_json()
    user_question = data.get("question", "").strip()
    use_generation = data.get("use_generation", True)
    max_chunks = data.get("max_chunks", 5)
    
    if not user_question:
        return jsonify({"error": "Pertanyaan kosong."})
    
    normalized_question = normalize_text(user_question)
    question_embedding = model.encode(normalized_question, convert_to_tensor=True)
    scores = util.cos_sim(question_embedding, corpus_embeddings)[0]
    
    top_results = torch.topk(scores, k=max_chunks)
    
    relevant_chunks = []
    for score, idx in zip(top_results.values, top_results.indices):
        chunk_idx = int(idx)
        chunk = all_chunks[chunk_idx]
        metadata = chunk_metadata[chunk['chunk_id']]
        
        relevant_chunks.append({
            **chunk,
            "score": float(score),
            "metadata": metadata
        })
    
    # Generate answer berdasarkan preferensi
    answer = ""
    answer_type = "fallback"
    
    try:
        if use_generation and GENERATION_ENABLED and qa_pipeline is not None:
            # Gabungkan context dari semua chunks
            combined_context = "\n\n".join([
                f"Dokumen {chunk['doc_id']} (Relevansi: {chunk['score']:.3f}):\n{chunk['text']}"
                for chunk in relevant_chunks[:3]  # Ambil 3 teratas saja
            ])
            
            generated_answer = generate_with_model(combined_context, user_question)
            
            if generated_answer and len(generated_answer.strip()) > 20:
                answer = generated_answer
                answer_type = "generated"
            else:
                # Fallback ke structured
                answer, answer_type = generate_hybrid_answer(user_question, relevant_chunks)
        else:
            # Langsung ke structured
            answer, answer_type = generate_hybrid_answer(user_question, relevant_chunks)
    
    except Exception as e:
        logger.error(f"Error in RAG endpoint: {e}")
        # Fallback ke simplest answer
        if relevant_chunks:
            best_chunk = relevant_chunks[0]
            answer = f"**Informasi dari {best_chunk['doc_id']}:**\n\n{best_chunk['text'][:300]}..."
        else:
            answer = "Maaf, saya tidak menemukan informasi yang cukup untuk menjawab pertanyaan Anda."
        answer_type = "fallback"
    
    top_scores = [float(score) for score in top_results.values[:3]]
    confidence = calculate_confidence_score(top_scores, answer_type)
    
    return jsonify({
        "question": user_question,
        "answer": answer,
        "answer_type": answer_type,
        "confidence": confidence,
        "top_scores": top_scores,
        "chunks_used": len(relevant_chunks)
    })


@app.route("/search_raw", methods=["POST"])
def search_raw():
    """Endpoint untuk melihat dokumen mentah"""
    user_question = request.form.get("question", "").strip()
    
    if not user_question:
        return jsonify({"error": "Pertanyaan kosong."})
    
    question_embedding = model.encode(user_question, convert_to_tensor=True)
    scores = util.cos_sim(question_embedding, corpus_embeddings)[0]
    
    top_k = 5
    results = []
    top_results = torch.topk(scores, k=top_k)
    
    for score, idx in zip(top_results.values, top_results.indices):
        chunk_idx = int(idx)
        chunk = all_chunks[chunk_idx]
        metadata = chunk_metadata[chunk['chunk_id']]
        
        results.append({
            "score": float(score),
            "doc_id": metadata['doc_id'],
            "sumber": metadata['sumber'],
            "tanggal_berlaku": metadata['tanggal_berlaku'],
            "section": chunk.get('section', 'content'),
            "text": chunk['text']
        })
    
    return jsonify({"results": results})

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "generation_enabled": GENERATION_ENABLED,
        "num_chunks": len(all_chunks),
        "num_documents": len(df),
        "model": "all-MiniLM-L6-v2"
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)