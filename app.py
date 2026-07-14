import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import subprocess
import os
import sys

# Import main function from our CLI tool
from main import main as run_pipeline

class VideoTranslatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("LocalDub Studio")
        self.root.geometry("600x700")
        self.root.resizable(False, False)
        
        # --- Variables ---
        self.video_url_var = tk.StringVar()
        self.source_lang_var = tk.StringVar(value="en")
        self.target_lang_var = tk.StringVar(value="es")
        self.voice_gender_var = tk.StringVar(value="male")
        self.whisper_model_var = tk.StringVar(value="base")
        self.ollama_model_var = tk.StringVar(value="michelrosselli/apertus:latest")
        self.evaluator_model_var = tk.StringVar(value="phi4")
        self.use_gpu_var = tk.BooleanVar(value=True)
        self.use_rvc_var = tk.BooleanVar(value=True)
        
        self.create_widgets()
        
    def create_widgets(self):
        style = ttk.Style()
        style.theme_use('clam')
        
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_label = ttk.Label(main_frame, text="🎙️ LocalDub Studio", font=("Helvetica", 16, "bold"))
        title_label.pack(pady=(0, 20))
        
        # 1. Video Input
        input_frame = ttk.LabelFrame(main_frame, text="1. Entrada de Video", padding="10")
        input_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(input_frame, text="Link de YouTube o Ruta Local:").pack(anchor=tk.W)
        url_entry = ttk.Entry(input_frame, textvariable=self.video_url_var, width=60)
        url_entry.pack(fill=tk.X, pady=5)
        
        def browse_file():
            filename = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.mkv *.webm *.avi")])
            if filename:
                self.video_url_var.set(filename)
                
        ttk.Button(input_frame, text="📂 Buscar archivo local", command=browse_file).pack(anchor=tk.E)
        
        # 2. Languages & Voice
        lang_frame = ttk.LabelFrame(main_frame, text="2. Idiomas y Voz", padding="10")
        lang_frame.pack(fill=tk.X, pady=5)
        
        langs = ["en", "es", "ru", "fr", "de", "it", "pt", "ja", "ko", "zh"]
        
        row1 = ttk.Frame(lang_frame)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="Origen:", width=10).pack(side=tk.LEFT)
        ttk.Combobox(row1, textvariable=self.source_lang_var, values=langs, width=5, state="readonly").pack(side=tk.LEFT, padx=5)
        
        ttk.Label(row1, text="Destino:", width=10).pack(side=tk.LEFT, padx=(20, 0))
        ttk.Combobox(row1, textvariable=self.target_lang_var, values=langs, width=5, state="readonly").pack(side=tk.LEFT, padx=5)
        
        row2 = ttk.Frame(lang_frame)
        row2.pack(fill=tk.X, pady=10)
        ttk.Label(row2, text="Voz:", width=10).pack(side=tk.LEFT)
        ttk.Combobox(row2, textvariable=self.voice_gender_var, values=["male", "female"], width=10, state="readonly").pack(side=tk.LEFT, padx=5)
        
        # 3. AI Models
        ai_frame = ttk.LabelFrame(main_frame, text="3. Modelos de IA", padding="10")
        ai_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(ai_frame, text="Whisper (Transcripción):").grid(row=0, column=0, sticky=tk.W, pady=2)
        ttk.Combobox(ai_frame, textvariable=self.whisper_model_var, values=["tiny", "base", "small", "medium", "large"], state="readonly").grid(row=0, column=1, sticky=tk.EW, padx=5, pady=2)
        
        ttk.Label(ai_frame, text="Ollama (Traductor):").grid(row=1, column=0, sticky=tk.W, pady=2)
        ttk.Entry(ai_frame, textvariable=self.ollama_model_var).grid(row=1, column=1, sticky=tk.EW, padx=5, pady=2)
        
        ttk.Label(ai_frame, text="Ollama (Juez/Crítico):").grid(row=2, column=0, sticky=tk.W, pady=2)
        ttk.Entry(ai_frame, textvariable=self.evaluator_model_var).grid(row=2, column=1, sticky=tk.EW, padx=5, pady=2)
        
        ai_frame.columnconfigure(1, weight=1)
        
        # 4. Settings
        settings_frame = ttk.LabelFrame(main_frame, text="4. Configuraciones Extra", padding="10")
        settings_frame.pack(fill=tk.X, pady=5)
        
        ttk.Checkbutton(settings_frame, text="Aceleración por GPU (NVIDIA)", variable=self.use_gpu_var).pack(anchor=tk.W, pady=2)
        ttk.Checkbutton(settings_frame, text="Clonar Voz con RVC (Buscará modelo en models/rvc/)", variable=self.use_rvc_var).pack(anchor=tk.W, pady=2)
        
        # 5. Run Button & Status
        self.status_var = tk.StringVar(value="Listo.")
        self.status_label = ttk.Label(main_frame, textvariable=self.status_var, foreground="gray", wraplength=550)
        self.status_label.pack(pady=10)
        
        self.run_btn = ttk.Button(main_frame, text="▶️ INICIAR TRADUCCIÓN", command=self.start_process, style="Accent.TButton")
        self.run_btn.pack(fill=tk.X, pady=5, ipady=10)
        
    def start_process(self):
        video_input = self.video_url_var.get().strip()
        if not video_input:
            messagebox.showerror("Error", "Por favor ingresa un link de YouTube o selecciona un video local.")
            return
            
        self.run_btn.config(state=tk.DISABLED)
        self.status_var.set("⏳ Iniciando proceso... Revisa la consola para más detalles.")
        
        # Run in a separate thread to prevent freezing the GUI
        thread = threading.Thread(target=self.run_pipeline_thread, args=(video_input,))
        thread.daemon = True
        thread.start()
        
    def download_youtube_video(self, url):
        self.status_var.set("📥 Descargando video de YouTube...")
        output_name = "youtube_video.mp4"
        
        # Remove old downloaded file if exists
        if os.path.exists(output_name):
            try:
                os.remove(output_name)
            except:
                pass
                
        command = [
            "yt-dlp", 
            "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
            "-o", output_name,
            url
        ]
        
        try:
            # Run yt-dlp synchronously
            process = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            return output_name
        except subprocess.CalledProcessError as e:
            raise Exception(f"Fallo al descargar YouTube. yt-dlp error:\n{e.stderr}")
        
    def run_pipeline_thread(self, video_input):
        try:
            target_video = video_input
            
            # 1. Download if YouTube URL
            if video_input.startswith("http://") or video_input.startswith("https://"):
                target_video = self.download_youtube_video(video_input)
                self.status_var.set(f"✅ Video descargado: {target_video}. Iniciando pipeline...")
            
            if not os.path.exists(target_video):
                raise Exception(f"No se pudo encontrar el video: {target_video}")
            
            # 2. Extract settings
            s_lang = self.source_lang_var.get()
            t_lang = self.target_lang_var.get()
            v_gender = self.voice_gender_var.get()
            w_model = self.whisper_model_var.get()
            o_model = self.ollama_model_var.get()
            e_model = self.evaluator_model_var.get()
            use_gpu = self.use_gpu_var.get()
            use_rvc = self.use_rvc_var.get()
            
            # Find RVC Model automatically based on language and gender if RVC is enabled
            rvc_model_path = None
            if use_rvc:
                rvc_dir = os.path.join("models", "rvc", v_gender, t_lang)
                if os.path.exists(rvc_dir):
                    pth_files = [f for f in os.listdir(rvc_dir) if f.endswith(".pth")]
                    if pth_files:
                        rvc_model_path = os.path.join(rvc_dir, pth_files[0])
            
            self.status_var.set(f"⚙️ Procesando: Transcribiendo -> Ollama -> TTS -> FFMPEG...")
            
            # 3. Run Core Pipeline
            run_pipeline(
                video_path=target_video,
                source_lang=s_lang,
                target_lang=t_lang,
                use_rvc=use_rvc,
                voice_gender=v_gender,
                rvc_model=rvc_model_path,
                whisper_model=w_model,
                translator_model="m2m100_418M", # Fallback, replaced by ollama
                use_gpu=use_gpu,
                ollama_model=o_model,
                evaluator_model=e_model
            )
            
            self.status_var.set("🎉 ¡Proceso finalizado con éxito! El video está en la carpeta 'output/'.")
            messagebox.showinfo("Éxito", "El video se ha traducido y generado correctamente.")
            
        except Exception as e:
            self.status_var.set(f"❌ Error: {str(e)}")
            messagebox.showerror("Error", str(e))
        finally:
            self.run_btn.config(state=tk.NORMAL)

if __name__ == "__main__":
    root = tk.Tk()
    
    # Optional: Basic theming config for a slightly better look
    style = ttk.Style(root)
    if "clam" in style.theme_names():
        style.theme_use("clam")
        
    app = VideoTranslatorApp(root)
    root.mainloop()
