import sys
sys.path.append('.')

from transformers import pipeline
import json

def test_generation():
    # Test model generation
    print("Testing Flan-T5-small generation...")
    
    qa_pipeline = pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        tokenizer="google/flan-t5-small",
        max_length=200,
        min_length=50,
        temperature=0.5
    )
    
    # Test cases
    test_cases = [
        {
            "context": """Penerbitan KTP-el Baru Untuk WNI:
Persyaratan:
- Telah berusia 17 tahun, sudah kawin, atau pernah kawin; dan
- Fotokopi KK.

Tata Cara:
1. Penduduk mengisi F-1.02;
2. Penduduk melampirkan fotokopi KK; dan
3. Dinas menerbitkan KTP-el Baru.""",
            "question": "Cara membuat KTP baru?"
        },
        {
            "context": """Pencatatan Biodata WNI Dalam Wilayah NKRI:
Persyaratan:
- Surat pengantar (asli) dari rukun tetangga dan rukun warga;
- Fotokopi dokumen atau bukti Peristiwa Kependudukan dan Peristiwa Penting; dan
- Fotokopi bukti pendidikan terakhir.""",
            "question": "Syarat membuat biodata WNI?"
        }
    ]
    
    for i, test in enumerate(test_cases):
        print(f"\nTest {i+1}: {test['question']}")
        print(f"Context: {test['context'][:100]}...")
        
        prompt = f"""Berdasarkan informasi berikut, jawab pertanyaan dengan jelas dan singkat.

Informasi:
{test['context']}

Pertanyaan: {test['question']}

Jawaban:"""
        
        result = qa_pipeline(prompt, max_length=200)
        answer = result[0]['generated_text'].strip()
        answer = answer.split("Jawaban:")[-1].strip()
        
        print(f"Generated Answer: {answer}")
        print("-" * 50)

if __name__ == "__main__":
    test_generation()