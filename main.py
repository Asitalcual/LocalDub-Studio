import whisper
from moviepy.video.io.VideoFileClip import VideoFileClip
from moviepy.audio.io.AudioFileClip import AudioFileClip
from gtts import gTTS
from transformers import pipeline
import os
import tempfile
import shutil
import subprocess
from pathlib import Path
import re
import mutagen
import argparse
from huggingface_hub import snapshot_download
import torch
import numpy as np
import sys
import concurrent.futures
# import soundfile as sf
# from fairseq import checkpoint_utils
# import fairseq
# import torchaudio

# === Clean filename from special characters ===
def sanitize_filename(name):
    return re.sub(r'[^a-zA-Z0-9_\-]', '_', name)

# === 0. Check for ffmpeg ===
def check_ffmpeg():
    if shutil.which("ffmpeg") is None:
        raise EnvironmentError("❌ ffmpeg not found. Install FFmpeg and add it to PATH.")

# === Get audio duration ===
def get_audio_duration(path):
    from mutagen.mp3 import MP3
    return MP3(path).info.length

# === Adjust audio speed to target duration ===
def adjust_audio_speed(input_path, output_path, target_duration):
    actual_duration = get_audio_duration(input_path)
    if actual_duration > target_duration:
        speed = actual_duration / target_duration
        if speed > 2.0:
            print(f"⚠️ Audio too long: {actual_duration:.2f}s > {target_duration:.2f}s, limited to 2x")
            speed = 2.0
        command = [
            "ffmpeg", "-y", "-i", input_path,
            "-filter:a", f"atempo={speed:.3f}",
            "-af", "silencedetect=n=-50dB:d=0.1",  # Detect silence
            output_path
        ]
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    elif actual_duration < target_duration * 0.8:  # If audio is too short
        # Add silence at the end to match duration
        silence_duration = target_duration - actual_duration
        command = [
            "ffmpeg", "-y", "-i", input_path,
            "-af", f"apad=pad_dur={silence_duration}",
            output_path
        ]
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    else:
        shutil.copy(input_path, output_path)
        return False

# === Language Support ===
SUPPORTED_LANGUAGES = {
    'en': 'English',
    'ru': 'Russian',
    'es': 'Spanish',
    'fr': 'French',
    'de': 'German',
    'it': 'Italian',
    'pt': 'Portuguese',
    'ja': 'Japanese',
    'ko': 'Korean',
    'zh': 'Chinese'
}

# Language code mapping for different models
LANGUAGE_CODES = {
    'whisper': {
        'en': 'en',
        'ru': 'ru',
        'es': 'es',
        'fr': 'fr',
        'de': 'de',
        'it': 'it',
        'pt': 'pt',
        'ja': 'ja',
        'ko': 'ko',
        'zh': 'zh'
    },
    'm2m100': {
        'en': 'en',
        'ru': 'ru',
        'es': 'es',
        'fr': 'fr',
        'de': 'de',
        'it': 'it',
        'pt': 'pt',
        'ja': 'ja',
        'ko': 'ko',
        'zh': 'zh'
    },
    'gtts': {
        'en': 'en',
        'ru': 'ru',
        'es': 'es',
        'fr': 'fr',
        'de': 'de',
        'it': 'it',
        'pt': 'pt',
        'ja': 'ja',
        'ko': 'ko',
        'zh': 'zh'
    }
}

# === Voice Selection ===
VOICE_OPTIONS = {
    'gtts': {
        'en': {'male': 'en', 'female': 'en'},
        'ru': {'male': 'ru', 'female': 'ru'},
        'es': {'male': 'es', 'female': 'es'},
        'fr': {'male': 'fr', 'female': 'fr'},
        'de': {'male': 'de', 'female': 'de'},
        'it': {'male': 'it', 'female': 'it'},
        'pt': {'male': 'pt', 'female': 'pt'},
        'ja': {'male': 'ja', 'female': 'ja'},
        'ko': {'male': 'ko', 'female': 'ko'},
        'zh': {'male': 'zh', 'female': 'zh'}
    },
    'rvc': {
        'male': {
            'en': 'models/rvc/male/en',
            'ru': 'models/rvc/male/ru',
            'es': 'models/rvc/male/es',
            'fr': 'models/rvc/male/fr',
            'de': 'models/rvc/male/de',
            'it': 'models/rvc/male/it',
            'pt': 'models/rvc/male/pt',
            'ja': 'models/rvc/male/ja',
            'ko': 'models/rvc/male/ko',
            'zh': 'models/rvc/male/zh'
        },
        'female': {
            'en': 'models/rvc/female/en',
            'ru': 'models/rvc/female/ru',
            'es': 'models/rvc/female/es',
            'fr': 'models/rvc/female/fr',
            'de': 'models/rvc/female/de',
            'it': 'models/rvc/female/it',
            'pt': 'models/rvc/female/pt',
            'ja': 'models/rvc/female/ja',
            'ko': 'models/rvc/female/ko',
            'zh': 'models/rvc/female/zh'
        }
    }
}

# === Model Configuration ===
MODEL_CONFIG = {
    'whisper': {
        'tiny': {'size': '75M', 'quality': 'low', 'speed': 'fast', 'cpu_ram': '1GB'},
        'base': {'size': '142M', 'quality': 'medium', 'speed': 'medium', 'cpu_ram': '1GB'},
        'small': {'size': '466M', 'quality': 'good', 'speed': 'medium', 'cpu_ram': '2GB'},
        'medium': {'size': '1.5B', 'quality': 'high', 'speed': 'slow', 'cpu_ram': '5GB'},
        'large': {'size': '2.9B', 'quality': 'best', 'speed': 'very slow', 'cpu_ram': '10GB'}
    },
    'translator': {
        'm2m100_418M': {
            'name': 'facebook/m2m100_418M',
            'quality': 'medium',
            'speed': 'fast'
        },
        'm2m100_1.2B': {
            'name': 'facebook/m2m100_1.2B',
            'quality': 'high',
            'speed': 'medium'
        },
        'nllb_200': {
            'name': 'facebook/nllb-200-distilled-600M',
            'quality': 'good',
            'speed': 'fast'
        },
        'nllb_600': {
            'name': 'facebook/nllb-200-1.3B',
            'quality': 'best',
            'speed': 'slow'
        }
    }
}

# === 1. Video transcription with Whisper ===
def transcribe_video(video_path, transcript_path, source_lang='en', model_size='base', use_gpu=False):
    print(f"🔍 Loading Whisper {model_size} model...")
    
    # Enhanced GPU detection and logging
    if use_gpu:
        if not torch.cuda.is_available():
            print("⚠️ GPU requested but CUDA is not available. Falling back to CPU.")
            device = "cpu"
        else:
            device = "cuda"
            print(f"💻 Using GPU: {torch.cuda.get_device_name(0)}")
            print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")
    else:
        device = "cpu"
        print("💻 Using CPU for transcription")
    
    # Load model with appropriate settings
    try:
        model = whisper.load_model(
            model_size,
            device=device,
            download_root=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
        )
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        if "CUDA" in str(e):
            print("⚠️ CUDA error detected. Falling back to CPU.")
            device = "cpu"
            model = whisper.load_model(
                model_size,
                device="cpu",
                download_root=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
            )
        else:
            raise e
    
    print("📼 Starting transcription...")
    
    # Configure transcription settings based on device
    transcribe_kwargs = {
        'language': LANGUAGE_CODES['whisper'][source_lang],
        'word_timestamps': True,
        'temperature': 0.0,  # Disable sampling for more consistent results
    }
    
    if device == "cpu":
        # CPU-optimized settings
        transcribe_kwargs.update({
            'fp16': False,  # Use full precision for CPU
            'beam_size': 3,  # Smaller beam size for CPU
            'best_of': 3,  # Fewer samples for CPU
            'condition_on_previous_text': False,  # Disable for faster CPU processing
        })
    else:
        # GPU settings
        transcribe_kwargs.update({
            'fp16': True,  # Use half precision for GPU
            'beam_size': 5,  # Larger beam size for GPU
            'best_of': 5,  # More samples for GPU
            'condition_on_previous_text': True,  # Enable for better quality
        })
    
    # Transcribe with configured settings
    result = model.transcribe(video_path, **transcribe_kwargs)
    
    # Process segments to create accurate chunks
    processed_segments = []
    current_segment = {
        'text': '',
        'start': None,
        'end': None,
        'words': []
    }
    
    # Maximum segment duration in seconds
    MAX_SEGMENT_DURATION = 5.0
    
    # Sentence ending punctuation
    sentence_endings = {'.', '!', '?', '...'}
    
    for segment in result['segments']:
        words = segment.get('words', [])
        if not words:
            continue
            
        # Process each word in the segment
        for word in words:
            # If this is a new segment
            if current_segment['start'] is None:
                current_segment = {
                    'text': word['word'],
                    'start': word['start'],
                    'end': word['end'],
                    'words': [word]
                }
            else:
                # Check if adding this word would exceed max duration
                would_exceed_duration = word['end'] - current_segment['start'] > MAX_SEGMENT_DURATION
                
                # Check if current segment ends with sentence ending
                current_text = current_segment['text'].strip()
                ends_with_sentence = any(current_text.endswith(end) for end in sentence_endings)
                
                if ends_with_sentence or would_exceed_duration:
                    # Save current segment and start a new one
                    processed_segments.append(current_segment)
                    current_segment = {
                        'text': word['word'],
                        'start': word['start'],
                        'end': word['end'],
                        'words': [word]
                    }
                else:
                    # Add word to current segment
                    current_segment['text'] += ' ' + word['word']
                    current_segment['end'] = word['end']
                    current_segment['words'].append(word)
    
    # Add the last segment if it exists
    if current_segment['text']:
        processed_segments.append(current_segment)
    
    # Write to file with proper formatting
    with open(transcript_path, "w", encoding="utf-8") as f:
        for seg in processed_segments:
            # Clean up the text
            text = seg['text'].strip()
            # Remove multiple spaces
            text = ' '.join(text.split())
            # Write with timing
            f.write(f"[{seg['start']:.2f} - {seg['end']:.2f}] {text}\n")
    
    print(f"✅ Transcribed {len(processed_segments)} segments")
    return processed_segments

# === 2. Text translation ===
def translate_text(texts, output_path, source_lang='en', target_lang='ru', model_name='m2m100_418M'):
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError:
        raise ImportError("❌ Required packages not found. Install them: pip install transformers sentencepiece")

    print(f"🌐 Loading translation model: {model_name}...")
    model_config = MODEL_CONFIG['translator'][model_name]
    
    # Set custom cache directory to local folder
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    os.makedirs(cache_dir, exist_ok=True)
    print(f"📥 Downloading model to: {cache_dir}")
    
    # Download model with progress bar
    snapshot_download(
        repo_id=model_config['name'],
        cache_dir=cache_dir,
        local_files_only=False,
        resume_download=True
    )
    
    print("🔄 Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_config['name'], cache_dir=cache_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_config['name'], cache_dir=cache_dir)
    
    if torch.cuda.is_available():
        model = model.cuda()
        print("🚀 Using GPU for translation")
    
    print("🔁 Translating text...")
    translations = []
    batch_size = 4  # Adjust based on your GPU memory
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        try:
            # Set source and target languages
            tokenizer.src_lang = LANGUAGE_CODES['m2m100'][source_lang]
            tokenizer.tgt_lang = LANGUAGE_CODES['m2m100'][target_lang]
            
            # Tokenize the batch
            encoded = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            if torch.cuda.is_available():
                encoded = {k: v.cuda() for k, v in encoded.items()}
            
            # Generate translation with improved parameters
            generated_tokens = model.generate(
                **encoded,
                forced_bos_token_id=tokenizer.get_lang_id(LANGUAGE_CODES['m2m100'][target_lang]),
                max_length=512,
                num_beams=5,
                length_penalty=0.6,
                no_repeat_ngram_size=3,
                early_stopping=True
            )
            
            # Decode the translations
            translated = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
            
            for orig, trans in zip(batch_texts, translated):
                print(f"Original ({SUPPORTED_LANGUAGES[source_lang]}): {orig[:50]}...")
                print(f"Translated ({SUPPORTED_LANGUAGES[target_lang]}): {trans[:50]}...")
                translations.append(trans)
            
        except Exception as e:
            print(f"⚠️ Translation error for batch {i//batch_size}: {str(e)}")
            print(f"Texts: {batch_texts}")
            translations.extend(batch_texts)  # Keep original text on error

    with open(output_path, "w", encoding="utf-8") as f:
        for line in translations:
            f.write(line + "\n")

    print(f"✅ Translated {len(translations)} segments")
    return translations

# === 2b. Text translation via Ollama ===
def translate_with_ollama(texts, output_path, source_lang='en', target_lang='ru', model_name='qwen2.5:1.5b'):
    import requests
    
    print(f"🌐 Loading Ollama model: {model_name}...")
    translations = []
    
    # Map languages for LLM prompt context
    lang_map = {
        'es': 'Spanish',
        'en': 'English',
        'ru': 'Russian',
        'fr': 'French',
        'de': 'German'
    }
    target_lang_name = lang_map.get(target_lang, target_lang)
    
    import re
    
    def clean_llm_output(raw_text):
        lines = raw_text.split('\n')
        cleaned_lines = []
        skip_phrases = ["here is", "translation:", "note:", "explanation:", "please note", "as an ai", "sure", "here's", "i translated", "the translation provided", "or, if you prefer"]
        for line in lines:
            line_lower = line.strip().lower()
            if any(line_lower.startswith(p) for p in skip_phrases) or not line.strip():
                continue
            cleaned_lines.append(line.strip())
            
        if not cleaned_lines:
            return raw_text.strip()
            
        res = " ".join(cleaned_lines)
        if res.startswith('"') and res.endswith('"'):
            res = res[1:-1]
        return res

    def process_text(index, text):
        system_prompt = f"You are a professional dubbing translator. You must translate the user's text into {target_lang_name}. Output ONLY the raw translated text. ABSOLUTELY NO NOTES, EXPLANATIONS, OR CONVERSATIONAL TEXT. DO NOT USE QUOTES."
        payload = {
            "model": model_name,
            "prompt": text,
            "system": system_prompt,
            "stream": False
        }
        max_retries = 2
        translated = text
        for attempt in range(max_retries):
            try:
                response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
                response.raise_for_status()
                raw_translated = response.json().get('response', '').strip()
                cleaned = clean_llm_output(raw_translated)
                
                if "explanation:" in cleaned.lower() or "note:" in cleaned.lower():
                    print(f"⚠️ Detected chatter on attempt {attempt+1}, retrying...")
                    continue
                    
                translated = cleaned
                break
            except Exception as e:
                print(f"⚠️ Ollama translation error for text '{text[:20]}...': {str(e)}")
                break
                
        print(f"Original: {text[:50]}...")
        print(f"Translated: {translated[:50]}...")
        return index, translated

    from concurrent.futures import ThreadPoolExecutor
    translations = [None] * len(texts)
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(process_text, i, text) for i, text in enumerate(texts)]
        for future in futures:
            idx, trans = future.result()
            translations[idx] = trans
            
    with open(output_path, "w", encoding="utf-8") as f:
        for line in translations:
            f.write(line + "\n")
            
    print(f"✅ Translated {len(translations)} segments using Ollama")
    return translations

# === 2c. Translation Evaluator (Critic) ===
def evaluate_and_correct_translation(texts, translations, evaluator_model, target_lang):
    import requests
    
    print(f"🧐 Evaluating translations with Critic model: {evaluator_model}...")
    final_translations = []
    
    lang_map = {
        'es': 'Spanish',
        'en': 'English',
        'ru': 'Russian',
        'fr': 'French',
        'de': 'German'
    }
    target_lang_name = lang_map.get(target_lang, target_lang)
    
    system_prompt = f"You are an expert bilingual editor evaluating a translation into {target_lang_name}. You will receive the original text, the current translation, and the context (previous texts). If the translation is perfectly natural, coherent, and correct in {target_lang_name}, you must output exactly 'OK'. If the translation is nonsensical, literal ('Tarzan' style), contains untranslated parts, or is grammatically incorrect, you must output ONLY the improved, natural translation in {target_lang_name}. Do not output any explanations or notes."

    def process_eval(index):
        orig = texts[index]
        curr_trans = translations[index]
        
        context = []
        if index > 0:
            context.append(f"Previous 1: {texts[index-1]}")
        if index > 1:
            context.append(f"Previous 2: {texts[index-2]}")
        context_str = "\n".join(context) if context else "None"
        
        prompt = f"Context:\n{context_str}\n\nOriginal Text: {orig}\nCurrent Translation: {curr_trans}\n\nEvaluation:"

        payload = {
            "model": evaluator_model,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False
        }
        
        try:
            response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
            response.raise_for_status()
            critic_resp = response.json().get('response', '').strip()
            
            if critic_resp.startswith('"') and critic_resp.endswith('"'):
                critic_resp = critic_resp[1:-1]
                
            critic_resp = critic_resp.replace('\n', ' ').replace('\r', '')
                
            if critic_resp.strip().upper() == "OK" or critic_resp.strip().upper().startswith("OK"):
                return index, curr_trans
            else:
                print(f"✨ Critic improved segment {index}:")
                print(f"   Old: {curr_trans}")
                print(f"   New: {critic_resp}")
                return index, critic_resp
        except Exception as e:
            print(f"⚠️ Critic evaluation error on segment {index}: {e}")
            return index, curr_trans

    from concurrent.futures import ThreadPoolExecutor
    final_translations = [None] * len(texts)
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(process_eval, i) for i in range(len(texts))]
        for future in futures:
            idx, result = future.result()
            final_translations[idx] = result
            
    return final_translations

# === 3. Generate TTS with timing ===
def process_single_tts(i, translated_text, seg, output_dir, base_name, target_lang, use_rvc, voice_gender, rvc_instance):
    idx = f"{i:04d}"
    temp_raw = output_dir / f"{base_name}_{idx}_raw.mp3"
    temp_path = output_dir / f"{base_name}_{idx}.mp3"
    
    # Get exact duration from original segment
    segment_duration = float(seg['end']) - float(seg['start'])
    print(f"Segment {i}: Original duration = {segment_duration:.2f}s")
    
    # Generate TTS with voice gender
    generate_tts_audio(translated_text, str(temp_raw), target_lang, use_rvc, voice_gender, rvc_instance)
    
    # Get actual TTS duration
    actual_duration = get_audio_duration(str(temp_raw))
    print(f"Segment {i}: TTS duration = {actual_duration:.2f}s")
    
    # Calculate required speed adjustment
    if actual_duration > segment_duration:
        speed = actual_duration / segment_duration
        if speed > 2.0:
            print(f"⚠️ Segment {i}: Audio too long ({actual_duration:.2f}s > {segment_duration:.2f}s), limited to 2x")
            speed = 2.0
        print(f"Segment {i}: Adjusting speed to {speed:.2f}x")
        
        # Adjust speed to match original duration
        command = [
            "ffmpeg", "-y", "-i", str(temp_raw),
            "-filter:a", f"atempo={speed:.3f}",
            str(temp_path)
        ]
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        # If TTS is shorter, add silence to match original duration
        silence_duration = segment_duration - actual_duration
        print(f"Segment {i}: Adding {silence_duration:.2f}s silence")
        
        command = [
            "ffmpeg", "-y", "-i", str(temp_raw),
            "-af", f"apad=pad_dur={silence_duration}",
            str(temp_path)
        ]
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    # Verify final duration
    final_duration = get_audio_duration(str(temp_path))
    print(f"Segment {i}: Final duration = {final_duration:.2f}s (target: {segment_duration:.2f}s)")
    
    return str(temp_path)

# === 3. Generate TTS with timing ===
def generate_tts_with_timing(texts, output_dir, base_name, segments, target_lang='ru', use_rvc=True, voice_gender='female', rvc_model=None):
    audio_files = []
    
    # Initialize RVC Converter ONCE (Singleton)
    rvc_instance = None
    if use_rvc and rvc_model:
        print("🔧 Initializing RVC Engine (Singleton) for all chunks...")
        rvc_instance = RVCConverter(rvc_model)
        
    import os
    max_threads = os.cpu_count() or 5
    print(f"🚀 Utilizing {max_threads} parallel threads for TTS synthesis...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as executor:
        futures = []
        for i, (translated_text, seg) in enumerate(zip(texts, segments)):
            futures.append(
                executor.submit(
                    process_single_tts, 
                    i, translated_text, seg, output_dir, base_name, target_lang, use_rvc, voice_gender, rvc_instance
                )
            )
        
        for future in concurrent.futures.as_completed(futures):
            # We don't append directly to keep order if needed, but actually we append in any order 
            # because the combine function uses alphabetical order of files! 
            audio_files.append(future.result())
            
    return audio_files

# === RVC Voice Conversion ===
class RVCConverter:
    def __init__(self, model_path, device="cuda", f0_method="rmvpe"):
        import torch
        self.device = device if torch.cuda.is_available() else "cpu"
        self.f0_method = f0_method
        print(f"🎵 Using device: {self.device} for RVC")
        
        self.model_path = None
        self.index_path = None
        
        self._find_model_files(model_path)
        
        # Check PyTorch CUDA compatibility for RVC (PyTorch 2.6 does not support sm_100/120 yet)
        rvc_device = self.device
        if rvc_device == "cuda":
            try:
                import torch
                major, minor = torch.cuda.get_device_capability()
                if major >= 10:  # RTX 5000+ (Blackwell) usually sm_100 or sm_120
                    print(f"⚠️ PyTorch does not support CUDA capability sm_{major}{minor} yet. Forcing CPU for RVC to prevent crash.")
                    rvc_device = "cpu"
            except Exception:
                pass

        # Load RVC model
        if self.model_path:
            try:
                from rvc_python.infer import RVCInference
                # Create instance and load model
                self.vc = RVCInference(device=rvc_device)
                try:
                    self.vc.load_model(model_path_or_name=self.model_path, index_path=self.index_path or "", version="v2")
                    print(f"🎧 Loaded RVC model (v2) from {self.model_path} on {rvc_device}")
                except RuntimeError as e:
                    if "size mismatch" in str(e):
                        print("⚠️ Detected v1 model disguised as v2, falling back to v1...")
                        self.vc.load_model(model_path_or_name=self.model_path, index_path=self.index_path or "", version="v1")
                        print(f"🎧 Loaded RVC model (v1) from {self.model_path} on {rvc_device}")
                    else:
                        raise e
            except Exception as e:
                print(f"❌ Error setting up rvc-python: {e}")
                self.vc = None
        else:
            self.vc = None
            
    def _find_model_files(self, model_path):
        import os
        if os.path.isfile(model_path) and model_path.endswith('.pth'):
            self.model_path = model_path
            # try to find index
            model_dir = os.path.dirname(model_path)
            index_files = [f for f in os.listdir(model_dir) if f.endswith('.index')]
            self.index_path = os.path.join(model_dir, index_files[0]) if index_files else None
        elif os.path.isdir(model_path):
            pth_files = [f for f in os.listdir(model_path) if f.endswith('.pth')]
            index_files = [f for f in os.listdir(model_path) if f.endswith('.index')]
            if pth_files:
                self.model_path = os.path.join(model_path, pth_files[0])
            self.index_path = os.path.join(model_path, index_files[0]) if index_files else None
        else:
            print(f"❌ Error: RVC model path '{model_path}' not found or invalid.")
        
    def convert_voice(self, audio_path, output_path):
        if getattr(self, 'vc', None) is None:
            print("⚠️ RVC model is not loaded correctly.")
            return False
            
        try:
            self.vc.set_params(f0up_key=0, f0method=self.f0_method)
            self.vc.infer_file(
                input_path=audio_path,
                output_path=output_path
            )
            print(f"✅ Voice converted successfully: {output_path}")
            return True
        except Exception as e:
            print(f"⚠️ RVC conversion error: {e}")
            return False

# === 4. TTS with gTTS and RVC ===
def generate_tts_audio(text, output_path, lang='ru', use_rvc=True, voice_gender='female', rvc_instance=None):
    try:
        # First try to use edge-tts for better voice quality and gender selection
        try:
            import edge_tts
            import asyncio
            
            async def generate_edge_tts():
                voice_map = {
                    'ru': {'male': 'ru-RU-DmitryNeural', 'female': 'ru-RU-SvetlanaNeural'},
                    'en': {'male': 'en-US-GuyNeural', 'female': 'en-US-JennyNeural'},
                    'es': {'male': 'es-MX-JorgeNeural', 'female': 'es-MX-DaliaNeural'},
                    'fr': {'male': 'fr-FR-DeniseNeural', 'female': 'fr-FR-HenriNeural'},
                    'de': {'male': 'de-DE-ConradNeural', 'female': 'de-DE-KatjaNeural'},
                    'it': {'male': 'it-IT-DiegoNeural', 'female': 'it-IT-ElsaNeural'},
                    'pt': {'male': 'pt-BR-AntonioNeural', 'female': 'pt-BR-FranciscaNeural'},
                    'ja': {'male': 'ja-JP-NanjoNeural', 'female': 'ja-JP-AiriNeural'},
                    'ko': {'male': 'ko-KR-InJoonNeural', 'female': 'ko-KR-SunHiNeural'},
                    'zh': {'male': 'zh-CN-YunxiNeural', 'female': 'zh-CN-XiaoxiaoNeural'}
                }
                
                voice = voice_map.get(lang, {}).get(voice_gender, f"{lang}-{voice_gender.upper()}-Neural")
                communicate = edge_tts.Communicate(text, voice)
                communicate.rate = "+0%"
                
                temp_path = output_path + ".temp.mp3"
                await communicate.save(temp_path)
            
            asyncio.run(generate_edge_tts())
            print(f"✅ Generated audio with Edge TTS using {voice_gender} voice")
            temp_path = output_path + ".temp.mp3"
            
        except ImportError:
            print("⚠️ Edge TTS not installed. Installing now...")
            subprocess.run([sys.executable, "-m", "pip", "install", "edge-tts"])
            print("✅ Edge TTS installed. Please run the script again.")
            return False
        except Exception as e:
            print(f"⚠️ Edge TTS failed: {e}, falling back to gTTS")
            from gtts import gTTS
            tts = gTTS(text, lang=VOICE_OPTIONS['gtts'].get(lang, {}).get(voice_gender, lang), slow=False)
            temp_path = output_path + ".temp.mp3"
            tts.save(temp_path)
            print(f"✅ Generated audio with gTTS using {lang} voice")
        
        # Apply RVC if requested, regardless of TTS engine
        if use_rvc and rvc_instance:
            rvc_temp_wav = output_path + ".rvc.wav"
            success = rvc_instance.convert_voice(temp_path, rvc_temp_wav)
            if success:
                # Convert RVC WAV output to MP3
                subprocess.run(["ffmpeg", "-y", "-i", rvc_temp_wav, "-c:a", "libmp3lame", "-q:a", "2", output_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                os.remove(rvc_temp_wav)
            if not success:
                print("⚠️ RVC conversion failed, using original TTS audio")
                shutil.copy(temp_path, output_path)
            os.remove(temp_path)
        else:
            shutil.move(temp_path, output_path)
            
        return True
    except Exception as e:
        print(f"⚠️ TTS error for \"{text[:30]}...\": {e}")
        return False

# === 5. Combine mp3 files ===
def combine_audio_segments(audio_dir, final_audio_dir, output_path):
    # Get list of mp3 files
    print("try search in audio_dir=", audio_dir)
    audio_files = sorted([f for f in os.listdir(audio_dir) if f.endswith(".mp3") and not f.endswith("_raw.mp3")])

    # Create list file for concatenation
    list_path = os.path.join(audio_dir, "list.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for file in audio_files:
            file_path = os.path.join(file)
            f.write(f"file '{file_path}'\n")

    # Convert final file path to absolute path
    print("Converting final file path to absolute path")
    print(final_audio_dir, "/", output_path)
    combined_path = os.path.join(final_audio_dir, output_path)
    os.makedirs(final_audio_dir, exist_ok=True)

    command = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_path,
        "-c", "copy", combined_path
    ]
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"✅ Combined audio file saved as {combined_path}")

# === 6. Replace audio track in video ===
def replace_audio(video_path, audio_path, output_path):
    print("🎬 Adding audio to video...")

    # ✅ Convert paths to POSIX (with forward slashes)
    video_path = Path(video_path).as_posix()
    audio_path = Path(audio_path).as_posix()
    output_path = Path(output_path).as_posix()

    command = f'ffmpeg -y -i "{video_path}" -i "{audio_path}" -c:v copy -map 0:v:0 -map 1:a:0 -shortest "{output_path}"'
    os.system(command)

# === Main function ===
def main(video_path, source_lang='en', target_lang='ru', use_rvc=True, voice_gender='female', rvc_model=None, whisper_model='base', translator_model='m2m100_418M', use_gpu=False, ollama_model=None, evaluator_model=None):
    check_ffmpeg()

    input_path = Path(video_path)
    base_name = sanitize_filename(input_path.stem)
    
    # Create output directory structure
    output_dir = Path("output") / base_name
    tts_chunks_dir = output_dir / "tts-chunks"
    output_dir.mkdir(parents=True, exist_ok=True)
    tts_chunks_dir.mkdir(parents=True, exist_ok=True)

    # Define all output file paths
    transcript_file = output_dir / "transcript.txt"
    translated_file = output_dir / "translated.txt"
    evaluated_file = output_dir / "evaluated.txt"
    dubbed_audio = output_dir / "audio_dubbed.mp3"
    final_output = output_dir / f"{base_name}_dubbed.mp4"

    # === Transcription ===
    if transcript_file.exists():
        print(f"⏩ Skipping transcription — found file {transcript_file}")
        segments = []
        with open(transcript_file, "r", encoding="utf-8") as f:
            for line in f:
                if "] " in line:
                    timing, text = line.split("] ", 1)
                    start, end = timing.strip("[]").split(" - ")
                    segments.append({
                        "text": text.strip(),
                        "start": float(start),
                        "end": float(end)
                    })
    else:
        print("🔍 Transcribing video...")
        segments = transcribe_video(video_path, transcript_file, source_lang, whisper_model, use_gpu)

    texts = [seg['text'] for seg in segments]

    # === Translation ===
    if evaluated_file.exists():
        print(f"⏩ Skipping translation and evaluation — found evaluated file {evaluated_file}")
        with open(evaluated_file, "r", encoding="utf-8") as f:
            translations = [line.strip() for line in f.readlines()]
    else:
        if translated_file.exists():
            print(f"⏩ Skipping translation — found file {translated_file}")
            with open(translated_file, "r", encoding="utf-8") as f:
                translations = [line.strip() for line in f.readlines()]
        else:
            if ollama_model:
                print(f"🌐 Translating text with Micro-LLM ({ollama_model})...")
                translations = translate_with_ollama(texts, translated_file, source_lang, target_lang, ollama_model)
            else:
                print("🌐 Translating text with seq2seq...")
                translations = translate_text(texts, translated_file, source_lang, target_lang, translator_model)
                
        # === Critic Evaluation ===
        if evaluator_model:
            print(f"🧐 Starting Critic Evaluation with {evaluator_model}...")
            translations = evaluate_and_correct_translation(texts, translations, evaluator_model, target_lang)
            with open(evaluated_file, "w", encoding="utf-8") as f:
                for line in translations:
                    f.write(line + "\n")

    # === TTS with timing ===
    expected_audio_files = [str(tts_chunks_dir / f"{base_name}_{i:04d}.mp3") for i in range(len(translations))]
    if all(os.path.exists(f) and os.path.getsize(f) > 0 for f in expected_audio_files):
        print("⏩ Skipping TTS audio generation — all audio files found in folder.")
        temp_audio_files = expected_audio_files
    else:
        print(f"🔊 Generating TTS audio with {voice_gender} voice...")
        temp_audio_files = generate_tts_with_timing(
            translations, 
            tts_chunks_dir, 
            base_name, 
            segments,
            target_lang,
            use_rvc,
            voice_gender,
            rvc_model
        )
        print(f"✅ Generated {len(temp_audio_files)} audio files")

    # === Combine audio ===
    if not dubbed_audio.exists():
        print("🎧 Combining audio segments...")
        combine_audio_segments(tts_chunks_dir, output_dir, "audio_dubbed.mp3")
    else:
        print(f"⏩ Skipping combination — found file {dubbed_audio}")

    # === Build final video ===
    if not final_output.exists():
        print("🎬 Creating final video...")
        replace_audio(video_path, dubbed_audio, final_output)
    else:
        print(f"⏩ Skipping build — found file {final_output}")

    print(f"🎉 Done! Result: {final_output}")

# === Entry point ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Translate video between different languages')
    parser.add_argument('video_path', help='Path to the video file to translate')
    parser.add_argument('--source-lang', '-s', choices=SUPPORTED_LANGUAGES.keys(), default='en',
                      help='Source language (default: en)')
    parser.add_argument('--target-lang', '-t', choices=SUPPORTED_LANGUAGES.keys(), default='ru',
                      help='Target language (default: ru)')
    parser.add_argument('--no-rvc', action='store_true', help='Disable RVC voice conversion')
    parser.add_argument('--voice-gender', '-g', choices=['male', 'female'], default='female',
                      help='Voice gender (default: female)')
    parser.add_argument('--rvc-model', '-m', help='Path to custom RVC model (optional)')
    parser.add_argument('--whisper-model', '-w', choices=MODEL_CONFIG['whisper'].keys(), default='base',
                      help='Whisper model size (default: base)')
    parser.add_argument('--translator-model', '-tr', choices=MODEL_CONFIG['translator'].keys(), default='m2m100_418M',
                      help='Translation seq2seq model (default: m2m100_418M)')
    parser.add_argument('--ollama-model', '-om', help='Use an Ollama Micro-LLM for natural translation (e.g., qwen2.5:1.5b). Overrides seq2seq model.')
    parser.add_argument('--evaluator-model', '-em', help='Ollama model to use as a Critic to evaluate and correct translations (e.g., llama3.1:8b).')
    parser.add_argument('--use-gpu', action='store_true', help='Use GPU for Whisper transcription')
    args = parser.parse_args()
    
    print(f"🌍 Translating from {SUPPORTED_LANGUAGES[args.source_lang]} to {SUPPORTED_LANGUAGES[args.target_lang]}")
    print(f"🎤 Using Whisper {args.whisper_model} model")
    
    if args.ollama_model:
        print(f"🌐 Using Micro-LLM {args.ollama_model} for translation")
    else:
        print(f"🌐 Using seq2seq {args.translator_model} for translation")
        
    if args.evaluator_model:
        print(f"🧐 Using Critic Model {args.evaluator_model} for evaluation")
    
    # Get RVC model path
    rvc_model = None
    if not args.no_rvc:
        if args.rvc_model:
            rvc_model = args.rvc_model
        else:
            rvc_model = VOICE_OPTIONS['rvc'][args.voice_gender][args.target_lang]
            if not os.path.exists(rvc_model):
                print(f"⚠️ RVC model not found at {rvc_model}, falling back to Edge TTS")
                args.no_rvc = True
    
    if args.no_rvc:
        print(f"🎤 Using Edge TTS with {args.voice_gender} voice")
    else:
        print(f"🎤 Using RVC with {args.voice_gender} voice")
    
    main(args.video_path, args.source_lang, args.target_lang, not args.no_rvc, args.voice_gender, rvc_model, args.whisper_model, args.translator_model, args.use_gpu, args.ollama_model, args.evaluator_model)
