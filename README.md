# 🌍 NLLB-200: No Language Left Behind
## Implementación de Arquitectura Transformer Encoder–Decoder para Traducción Automática

[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2207.04672-red)](https://arxiv.org/abs/2207.04672)
[![HuggingFace](https://img.shields.io/badge/Model-facebook%2Fnllb--200--distilled--600M-yellow)](https://huggingface.co/facebook/nllb-200-distilled-600M)
[![Dataset](https://img.shields.io/badge/Dataset-FLORES--200-blue)](https://huggingface.co/datasets/facebook/flores)
[![License](https://img.shields.io/badge/License-CC--BY--NC--4.0-green)](https://creativecommons.org/licenses/by-nc/4.0/)

**Curso:** Procesamiento de Datos Secuenciales  
**Proyecto Final**

**Integrantes:**
- Carlos Pérez
- *[Integrante 2]*
- *[Integrante 3]*
- *[Integrante 4]*

---

## 1. Resumen (Abstract)

Este proyecto implementa para inferencia el modelo **NLLB-200** (*No Language Left Behind*) de Meta AI, una arquitectura **Transformer encoder–decoder** entrenada para traducción automática entre 200 idiomas. El trabajo se centra en comprender en profundidad la arquitectura del modelo —incluyendo el mecanismo de atención, los tensores Q/K/V y el cross-attention— y en demostrar su funcionamiento mediante una implementación funcional con visualización interactiva de resultados.

El modelo fue evaluado en el dataset oficial **FLORES-200** (benchmark del paper) sobre la dirección español→inglés, obteniendo un **BLEU score de 30.00** con el checkpoint `nllb-200-distilled-600M` (615M parámetros) en GPU NVIDIA RTX 5080, con un tiempo promedio de inferencia de **0.37 segundos por oración**.

---

## 2. Introducción

### Artículo base
**No Language Left Behind: Scaling Human-Centered Machine Translation**  
NLLB Team, Meta AI — *arXiv:2207.04672* (2022)  
🔗 https://arxiv.org/abs/2207.04672  
🔗 Repositorio oficial: https://github.com/facebookresearch/fairseq/tree/nllb  
🔗 Pesos preentrenados: https://huggingface.co/facebook/nllb-200-distilled-600M

### Contexto del problema

La traducción automática ha avanzado enormemente en los últimos años, pero sus beneficios han estado concentrados en un pequeño subconjunto de idiomas mayoritarios. De los más de 7.000 idiomas existentes, los sistemas comerciales como Google Translate o DeepL cubren bien apenas ~100, dejando fuera a miles de millones de hablantes de lenguas minoritarias.

### Motivación

El paper NLLB surge de entrevistas con hablantes nativos de lenguas de bajos recursos (wayuunaiki, quechua, luganda, entre otras) para entender el impacto real de la falta de herramientas de traducción en su acceso a educación, salud e información. Esta perspectiva humana motivó el diseño técnico del sistema.

### Objetivo del proyecto

Implementar NLLB-200 para inferencia, comprender su arquitectura Transformer encoder–decoder, analizar el mecanismo de atención y los tensores Q/K/V, y evaluar su desempeño en el dataset oficial FLORES-200.

---

## 3. Marco Teórico

### Arquitectura Transformer Encoder–Decoder

NLLB-200 implementa la arquitectura **Transformer encoder–decoder** propuesta originalmente por Vaswani et al. en *"Attention is All You Need"* (2017), extendida para traducción masiva multilingüe.

```
Texto ES → tokenizer (BPE, 256K vocab) → IDs + src_lang=spa_Latn
    |
ENCODER (12 capas)
  Cada capa: self-attn (Q=K=V=X, sin máscara) → FFN → LayerNorm + residual
    |
Hidden states (seq_len × 1024)  ← representación del texto fuente
    |  ← cross-attention (Q=decoder, K=V=encoder)
DECODER (12 capas, forzado: first token = eng_Latn)
  Cada capa: masked self-attn → cross-attn → FFN → LayerNorm + residual
    |  (genera un token a la vez, autoregresivo)
Texto EN final
```

### Mecanismo de Atención

La fórmula central del Transformer es:

$$Attention(Q, K, V) = softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Donde:
- **Q (Query):** lo que el token actual busca — `Q = X @ W_Q`
- **K (Key):** lo que cada token ofrece para comparación — `K = X @ W_K`  
- **V (Value):** la información que se entrega si es relevante — `V = X @ W_V`
- **d_k = 64** (= d_model/n_heads = 1024/16): factor de escala para estabilidad numérica

### Tipos de atención en NLLB

| Componente | Tipo | Q | K, V | Máscara |
|---|---|---|---|---|
| Encoder | Self-attention | Encoder | Encoder | No (bidireccional) |
| Decoder | Masked self-attention | Decoder | Decoder | Sí (causal) |
| Decoder | **Cross-attention** | Decoder | **Encoder** | No |

El **cross-attention** es el componente que define la arquitectura encoder–decoder: permite que cada token generado "consulte" la representación completa del texto fuente.

### Innovaciones de NLLB vs Transformer clásico

1. **200 idiomas en un único modelo** usando `forced_bos_token_id` para controlar el idioma destino
2. **FLORES-200:** nuevo benchmark humano paralelo en 200 idiomas
3. **Mixture of Experts (MoE):** variante de 54B parámetros con FFN especializados por token
4. **Back-translation masiva:** datos sintéticos para idiomas de bajos recursos (+44% BLEU)
5. **Curriculum learning:** entrenamiento progresivo de idiomas mayoritarios a minoritarios

---

## 4. Metodología

### Herramientas utilizadas

| Herramienta | Versión | Uso |
|---|---|---|
| Python | 3.12 | Lenguaje principal |
| PyTorch | 2.12.0+cu128 | Framework de deep learning |
| HuggingFace Transformers | 4.x | Carga del modelo y tokenizer |
| CUDA | 12.8 | Aceleración GPU (RTX 5080) |
| sacrebleu | 2.x | Métrica BLEU de evaluación |
| matplotlib | 3.x | Visualizaciones |
| Streamlit | 1.x | Demo interactiva |

### Modelo preentrenado

- **Checkpoint:** `facebook/nllb-200-distilled-600M`
- **Parámetros:** 615.1M
- **Arquitectura:** Transformer encoder–decoder (m2m_100)
- **Capas:** 12 encoder + 12 decoder
- **d_model:** 1024, **n_heads:** 16, **FFN dim:** 4096
- **Vocabulario:** 256,204 tokens (BPE multilingüe)
- **Licencia:** CC-BY-NC-4.0

### Proceso de inferencia

```python
# Cargar modelo
tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M").to("cuda")

# Traducir ES → EN
tokenizer.src_lang = "spa_Latn"
inputs = tokenizer(texto, return_tensors="pt").to("cuda")
output = model.generate(
    **inputs,
    forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"),
    num_beams=4,
    max_length=200
)
traduccion = tokenizer.batch_decode(output, skip_special_tokens=True)[0]
```

---

## 5. Desarrollo e Implementación

### Estructura del repositorio

```
nllb-encoder-decoder-project/
├── notebooks/
│   ├── sustentacion_nllb.ipynb     ← Notebook maestro de sustentación
│   ├── 01_arquitectura_nllb.ipynb  ← Exploración de la arquitectura
│   └── 03_evaluacion_FLORES200.ipynb
├── src/
│   └── inference.py                ← Módulo de inferencia reusable
├── app/
│   └── streamlit_app.py            ← Demo interactiva con Streamlit
├── data/
│   └── flores200_dataset/          ← Dataset oficial FLORES-200
│       └── devtest/
│           ├── spa_Latn.devtest
│           └── eng_Latn.devtest
├── results/
│   ├── evaluacion_flores200.csv    ← Resultados de evaluación
│   ├── atencion_encoder.png        ← Mapa de atención
│   └── resultados_evaluacion.png   ← Gráficos de BLEU y tiempos
└── evaluar_flores.py               ← Script de evaluación BLEU
```

### Cómo cargar los pesos preentrenados

Los pesos se descargan automáticamente desde HuggingFace en la primera ejecución (~2.5 GB):

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")
tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
```

### Preprocesamiento e inferencia

1. **Tokenización:** el texto se divide en subpalabras BPE y se agrega el token de idioma fuente (`spa_Latn`)
2. **Encoder:** procesa los tokens y produce representaciones contextualizadas (seq_len × 1024)
3. **Decoder:** genera la traducción token a token, forzando el token de idioma destino como primer token (`eng_Latn`)
4. **Decodificación:** los IDs generados se convierten a texto

---

## 6. Resultados y Análisis

### Evaluación cuantitativa con FLORES-200

| Métrica | Valor |
|---|---|
| Dataset | FLORES-200 devtest (oficial del paper) |
| Dirección | Español → Inglés |
| Oraciones evaluadas | 50 |
| **BLEU score** | **30.00** |
| Tiempo promedio por oración | 0.366s |
| Dispositivo | NVIDIA GeForce RTX 5080 (16GB) |

### Comparación con variantes del paper

| Modelo | Parámetros | BLEU ES→EN |
|---|---|---|
| **nllb-200-distilled-600M (nuestro)** | **615M** | **~30** |
| nllb-200-distilled-1.3B | 1.3B | ~33 |
| nllb-200-3.3B | 3.3B | ~35 |
| nllb-moe-54b (paper) | 54B | ~54 |

### Ejemplo de traducción

| Campo | Texto |
|---|---|
| **Entrada (ES)** | *"Actualmente, tenemos ratones de cuatro meses de edad que antes solían ser diabéticos y que ya no lo son"* |
| **NLLB (salida)** | *"Currently, we have four-month-old mice that used to be diabetic and are no longer"* |
| **Referencia humana** | *"We now have 4-month-old mice that are non-diabetic that used to be diabetic"* |

### Visualizaciones

Los mapas de atención del encoder muestran patrones semánticos claros: la diagonal principal refleja la auto-atención de cada token, mientras que los patrones off-diagonal capturan dependencias sintácticas entre palabras (sujeto-verbo, sustantivo-adjetivo).

---

## 7. Conclusiones

### Aprendizajes

1. **El cross-attention es el componente definitorio** de una arquitectura encoder–decoder: sin él, el decoder no puede acceder a la información del texto fuente.
2. **La escala importa:** el modelo de 600M logra BLEU ~30, mientras que el MoE de 54B del paper alcanza ~54. El trade-off calidad/costo computacional es claro.
3. **FLORES-200 es más que un dataset:** es una metodología de evaluación rigurosa con traducciones humanas profesionales en 200 idiomas, un aporte científico en sí mismo.
4. **Los tokens de idioma** son una solución elegante para controlar 200 idiomas con un único modelo, sin necesidad de modificar pesos.

### Limitaciones

- Máximo 512 tokens de entrada (textos largos se truncan)
- Calidad desigual entre idiomas de alto y bajo recurso
- Solo traducción texto-texto (no audio, imágenes ni documentos)
- Licencia CC-BY-NC-4.0: solo para investigación, no comercial
- El modelo distilled-600M tiene menor calidad que el MoE-54B del paper

### Posibles mejoras

- Evaluar con las 1012 oraciones completas de FLORES-200 (no solo 50)
- Comparar con el modelo de 1.3B para ver la diferencia en calidad
- Implementar evaluación EN→ES (dirección inversa)
- Agregar métricas chrF++ y COMET (métricas adicionales del paper)
- Explorar fine-tuning ligero para español colombiano con acentos regionales

---

## 8. Referencias

1. NLLB Team, Costa-jussà, M. R., Cross, J., et al. (2022). **No Language Left Behind: Scaling Human-Centered Machine Translation**. *arXiv:2207.04672*. https://arxiv.org/abs/2207.04672

2. Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). **Attention Is All You Need**. *NeurIPS 2017*. https://arxiv.org/abs/1706.03762

3. Meta AI. (2022). **facebook/nllb-200-distilled-600M** [Model]. HuggingFace. https://huggingface.co/facebook/nllb-200-distilled-600M

4. Meta AI. (2022). **facebook/flores** [Dataset]. HuggingFace. https://huggingface.co/datasets/facebook/flores

5. Post, M. (2018). **A Call for Clarity in Reporting BLEU Scores**. *WMT 2018*. https://arxiv.org/abs/1804.08771

6. Federmann, C., Koehn, P., & Monz, C. (2022). **FLORES-200: A Large-Scale Multilingual Translation Benchmark**. *EMNLP 2022*.

---

## Instalación y uso

### Requisitos

- Python 3.12+
- GPU NVIDIA con CUDA 12.8+ (recomendado)
- ~5 GB de espacio en disco (modelo + dataset)

### Setup

```powershell
# Clonar el repositorio
git clone https://github.com/PRShanks/nllb-encoder-decoder-project.git
cd nllb-encoder-decoder-project

# Crear entorno con uv
uv venv
.\.venv\Scripts\activate

# Instalar PyTorch con CUDA
python -m pip install --pre torch torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# Instalar dependencias
python -m pip install transformers sentencepiece accelerate streamlit sacrebleu pandas matplotlib jupyter
```

### Ejecutar notebook de sustentación

```powershell
# Abrir VS Code en el proyecto
code .
# Abrir notebooks/sustentacion_nllb.ipynb y ejecutar con kernel nllb-encoder-decoder-project
```

### Ejecutar evaluación BLEU

```powershell
python evaluar_flores.py
```

### Ejecutar demo Streamlit

```powershell
streamlit run app/streamlit_app.py
```
