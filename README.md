# LocalDub Studio (formerly VideoTranslator)

Herramienta de automatización para la traducción y doblaje de videos. Integra reconocimiento de voz, traducción basada en modelos de lenguaje locales (LLMs), evaluación semántica y síntesis de voz neuronal con clonación de audio (RVC), manteniendo la sincronización temporal original.

## Tabla de Contenidos
- [Características Principales](#características-principales)
- [Requisitos Previos](#requisitos-previos)
- [Instalación y Configuración](#instalación-y-configuración)
- [Guía de Uso (GUI y CLI)](#guía-de-uso)
  - [Uso mediante Interfaz Gráfica (GUI)](#método-1-uso-mediante-interfaz-gráfica-gui)
  - [Uso mediante Interfaz de Línea de Comandos (CLI)](#método-2-uso-mediante-línea-de-comandos-cli)
- [Arquitectura del Sistema](#arquitectura-del-sistema)
- [Estructura de Modelos RVC](#estructura-de-modelos-rvc)
- [Idiomas Soportados](#idiomas-soportados)
- [Solución de Problemas Frecuentes](#solución-de-problemas-frecuentes)
- [Agradecimientos](#agradecimientos)

---

## Características Principales

- **Transcripción de Audio**: Extracción de texto a partir de video utilizando `Whisper` (con soporte para ejecución en CPU y GPU).
- **Traducción mediante IA Local**: Integración con [Ollama](https://ollama.com/) para procesar traducciones contextuales mediante modelos como *Qwen* o *Apertus*.
- **Evaluación Semántica (Critic)**: Implementación de un modelo secundario (ej. *Phi-4*) encargado de validar y corregir la coherencia gramatical de las traducciones.
- **Síntesis de Voz (Edge TTS)**: Generación de audio utilizando los modelos neuronales de Microsoft Edge TTS.
- **Clonación de Voz (RVC)**: Aplicación de inferencia RVC sobre los audios generados para emular perfiles vocales específicos.
- **Procesamiento Concurrente**: Utilización de `ThreadPoolExecutor` para paralelizar las peticiones a la API de Ollama y la síntesis de audio, optimizando los tiempos de procesamiento según la cantidad de hilos disponibles en el procesador.
- **Gestión de Excepciones de Hardware**: Tolerancia a fallos para arquitecturas incompatibles de GPU (ej. NVIDIA Serie 5000), derivando automáticamente el procesamiento de RVC a la CPU para asegurar la estabilidad operativa.

---

## Requisitos Previos

1. **Python 3.10+**
2. **FFmpeg**: Instalado y configurado en las variables de entorno (PATH) del sistema operativo.
3. **Ollama**: Instalado localmente para el alojamiento de modelos de traducción. [Enlace de descarga](https://ollama.com/)
4. (Opcional) **NVIDIA GPU**: Hardware recomendado para acelerar los modelos acústicos (Whisper y RVC).

---

## Instalación y Configuración

**1. Preparación del entorno virtual:**
```bash
git clone https://github.com/davy1ex/videoTranslator.git
cd videoTranslator
python -m venv venv

# En Windows:
venv\Scripts\activate
# En Linux/MacOS:
# source venv/bin/activate

pip install -r requirements.txt
```

**2. Descarga de modelos en Ollama:**
Ejecute los siguientes comandos en la terminal para descargar los modelos base. Este proceso requiere realizarse únicamente durante la configuración inicial:
```bash
ollama run michelrosselli/apertus:latest
ollama run phi4
```

---

## Guía de Uso

El sistema puede ser operado mediante una interfaz de usuario o a través de comandos directos para su integración en scripts automáticos.

### Método 1: Uso mediante Interfaz Gráfica (GUI)
Para iniciar la interfaz de usuario, ejecute el siguiente comando:
```bash
python app.py
```
El entorno visual permite:
1. Proveer una URL de YouTube (gestionada internamente mediante `yt-dlp`) o seleccionar un archivo local.
2. Definir los parámetros de idioma de origen y destino.
3. Seleccionar el perfil de voz (Masculino/Femenino).
4. Ejecutar el pipeline de procesamiento completo.

---

### Método 2: Uso mediante Línea de Comandos (CLI)
Para procesar archivos locales directamente, asegúrese de ubicar el video en el directorio raíz (ej. `test_video.mp4`) y ejecute:

```bash
python main.py test_video.mp4 -s en -t es -w base -g male --use-gpu --ollama-model michelrosselli/apertus:latest --evaluator-model phi4
```

**Parámetros CLI disponibles:**
- `test_video.mp4`: Archivo de video de entrada.
- `-s en`: Código del idioma de origen.
- `-t es`: Código del idioma de destino.
- `-w base`: Modelo de Whisper a utilizar (`tiny`, `base`, `small`, `medium`).
- `-g male`: Perfil de voz objetivo (`male`, `female`).
- `--use-gpu`: Habilita la aceleración por hardware (NVIDIA CUDA).
- `--ollama-model michelrosselli/apertus:latest`: Identificador del modelo primario de traducción.
- `--evaluator-model phi4`: Identificador del modelo secundario (evaluador semántico).
- `--no-rvc`: Desactiva el módulo de clonación de voz, preservando el audio nativo de Edge TTS.

---

## Arquitectura del Sistema

El pipeline opera de forma modular y gestiona el estado del procesamiento mediante almacenamiento en caché. En caso de interrupción, el sistema reanuda las operaciones a partir de la última fase completada:

1. **Extracción y Transcripción**: `output/nombre_video/transcript.txt`
2. **Traducción Inicial**: `output/nombre_video/translated_[lang].txt`
3. **Evaluación de Coherencia**: `output/nombre_video/evaluated_[lang].txt`
4. **Síntesis y Clonación**: Archivos `.mp3` generados iterativamente en `output/nombre_video/tts-chunks`.
5. **Ensamblaje y Postprocesamiento**: Ajuste de velocidad mediante el filtro `atempo` de FFmpeg para igualar la duración original y multiplexación en el archivo final `output/nombre_video/video_dubbed.mp4`.

---

## Estructura de Modelos RVC

El módulo de clonación de voz requiere que los pesos del modelo (`.pth` y `.index`) estén clasificados jerárquicamente por género e idioma. El sistema aplicará automáticamente el primer modelo compatible detectado.

Estructura de directorios requerida:
```text
models/
└── rvc/
    ├── male/
    │   └── es/
    │       └── modelo_ejemplo.pth
    └── female/
        └── es/
            └── modelo_ejemplo.pth
```

## Idiomas Soportados

Soporte nativo mediante los identificadores estándar:
- English (`en`)
- Spanish (`es`)
- Russian (`ru`)
- French (`fr`)
- German (`de`)
- Italian (`it`)
- Portuguese (`pt`)
- Japanese (`ja`)
- Korean (`ko`)
- Chinese (`zh`)

---

## Solución de Problemas Frecuentes

1. **Incompatibilidad de Arquitectura CUDA (`sm_120`) en gráficas Serie 5000:**
   - La dependencia `rvc-python` carece de binarios precompilados para la arquitectura Blackwell. El sistema detecta esta excepción y redirige dinámicamente las inferencias del modelo RVC a la CPU, garantizando la continuidad operativa.

2. **Excepción `mutagen.mp3.HeaderNotFoundError` durante el ensamblaje:**
   - Ciertos modelos RVC exportan bloques de audio con encabezados `.wav` incorrectamente identificados. Este comportamiento es subsanado mediante una etapa intermedia de recodificación forzada con FFmpeg antes del ensamblaje.

3. **Bloqueo durante la etapa de evaluación:**
   - Verifique que el servicio local de Ollama se encuentra en ejecución (`http://localhost:11434`) y que los modelos requeridos fueron descargados apropiadamente.

## Agradecimientos

- [OpenAI Whisper](https://github.com/openai/whisper) por las capacidades de reconocimiento automático de voz.
- [Ollama](https://ollama.com/) por el entorno de despliegue local de modelos de lenguaje.
- [Edge TTS](https://github.com/rany2/edge-tts) por la infraestructura de síntesis neuronal.
- [RVC Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) por la arquitectura subyacente de conversión de voz.
- [davy1ex](https://github.com/davy1ex/videoTranslator) por la lógica fundacional de alineamiento audiovisual.