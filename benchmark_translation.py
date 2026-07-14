import time
import requests
import json
import psutil
import gc
from pathlib import Path

try:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
except ImportError:
    print("Error: transformers/torch not installed.")
    exit(1)

def get_gpu_memory():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 ** 2)
    return 0

def get_ram_memory():
    process = psutil.Process()
    return process.memory_info().rss / (1024 ** 2)

def benchmark_seq2seq(texts, model_name, src_lang_code, tgt_lang_code):
    print(f"\nLoading {model_name}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    
    if "m2m100" in model_name:
        tokenizer.src_lang = src_lang_code
        forced_bos_token_id = tokenizer.get_lang_id(tgt_lang_code)
    elif "nllb" in model_name:
        tokenizer.src_lang = src_lang_code
        forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang_code)
    
    print(f"{model_name} RAM: {get_ram_memory():.2f} MB | VRAM: {get_gpu_memory():.2f} MB")
    
    translations = []
    start_time = time.time()
    
    for text in texts:
        encoded = tokenizer(text, return_tensors="pt").to(device)
        generated_tokens = model.generate(**encoded, forced_bos_token_id=forced_bos_token_id, max_length=512)
        result = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        translations.append(result)
        
    end_time = time.time()
    total_time = end_time - start_time
    
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    return translations, total_time

def benchmark_ollama_llm(texts, model_name):
    print(f"\nTesting {model_name} (Ollama)...")
    
    translations = []
    start_time = time.time()
    
    system_prompt = "Translate the following English text to natural Latin American Spanish. Output ONLY the translation without any introduction, quotes, or additional text. Do not explain anything. Do not be conversational."
    
    for text in texts:
        payload = {
            "model": model_name,
            "prompt": f"{system_prompt}\n\nEnglish: {text}\nSpanish:",
            "stream": False,
            "options": {
                "temperature": 0.1
            }
        }
        
        try:
            response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()["response"].strip()
            
            if result.startswith('"') and result.endswith('"'):
                result = result[1:-1]
                
            translations.append(result)
        except Exception as e:
            translations.append(f"[ERROR: {e}]")
            
    end_time = time.time()
    total_time = end_time - start_time
    
    return translations, total_time

if __name__ == "__main__":
    transcript_path = Path("output/test_video/transcript.txt")
    if not transcript_path.exists():
        print(f"Error: {transcript_path} not found.")
        exit(1)
        
    # Read texts
    texts = []
    with open(transcript_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("]", 1)
            if len(parts) > 1:
                texts.append(parts[1].strip())
                
    print(f"Found {len(texts)} segments to translate.")
    
    # 1. Run M2M100 (Disabled for speed - uncomment to run)
    m2m_trans, m2m_time = [], 0.0
    # m2m_trans, m2m_time = benchmark_seq2seq(texts, "facebook/m2m100_418M", "en", "es")
    
    # 2. Run NLLB-200 (Disabled for speed - uncomment to run)
    nllb_trans, nllb_time = [], 0.0
    # nllb_trans, nllb_time = benchmark_seq2seq(texts, "facebook/nllb-200-distilled-600M", "eng_Latn", "spa_Latn")
    
    # 3. Run Qwen2.5 (Micro-LLM via Ollama)
    qwen_trans, qwen_time = benchmark_ollama_llm(texts, "qwen2.5:1.5b")
    
    # 4. Run Apertus (Specialized Translation LLM via Ollama)
    apertus_trans, apertus_time = benchmark_ollama_llm(texts, "michelrosselli/apertus:latest")
    
    # 5. Print Results
    print("\n" + "="*60)
    print("📊 NEW BENCHMARK RESULTS (NATURALNESS VS SPEED)")
    print("="*60)
    print(f"Qwen2.5:1.5b Time      : {qwen_time:.2f} seconds")
    print(f"Apertus:latest Time    : {apertus_time:.2f} seconds")
    print("\n--- QUALITATIVE COMPARISON ---")
    
    for i, orig in enumerate(texts):
        print(f"\n[{i+1}] ORIGINAL: {orig}")
        print(f"    QWEN2.5-1.5B       : {qwen_trans[i]}")
        print(f"    APERTUS-LATEST     : {apertus_trans[i]}")

