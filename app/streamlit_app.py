import streamlit as st
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import time

st.set_page_config(page_title='NLLB-200 Traductor', page_icon='🌍', layout='wide')
st.title('🌍 NLLB-200: No Language Left Behind')
st.markdown('**Traduccion automatica entre 200 idiomas** — Meta AI (2022)')
st.divider()

MODEL_NAME = 'facebook/nllb-200-distilled-600M'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

@st.cache_resource(show_spinner='Cargando modelo NLLB-200...')
def cargar():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mod = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)
    mod.eval()
    return mod, tok

st.info(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}')

modelo, tokenizer = cargar()
st.success('Modelo cargado correctamente')

IDIOMAS = {
    'Espanol': 'spa_Latn',
    'Ingles': 'eng_Latn',
    'Frances': 'fra_Latn',
    'Portugues': 'por_Latn',
    'Aleman': 'deu_Latn',
    'Italiano': 'ita_Latn',
    'Quechua': 'quy_Latn',
}

col1, col2 = st.columns(2)

with col1:
    origen = st.selectbox('Idioma de origen:', list(IDIOMAS.keys()), index=0)
    texto = st.text_area('Texto a traducir:', height=180,
                         placeholder='Escribe aqui el texto...')

with col2:
    destino = st.selectbox('Idioma de destino:', list(IDIOMAS.keys()), index=1)
    resultado = st.empty()

if st.button('Traducir', type='primary', use_container_width=True):
    if texto.strip():
        with st.spinner('Traduciendo...'):
            tokenizer.src_lang = IDIOMAS[origen]
            inputs = tokenizer(texto, return_tensors='pt', padding=True).to(DEVICE)
            tgt_id = tokenizer.convert_tokens_to_ids(IDIOMAS[destino])
            t0 = time.time()
            with torch.no_grad():
                out = modelo.generate(**inputs, forced_bos_token_id=tgt_id,
                                      max_length=200, num_beams=4)
            elapsed = time.time() - t0
            trad = tokenizer.batch_decode(out, skip_special_tokens=True)[0]
        
        with col2:
            st.text_area('Traduccion:', value=trad, height=180, disabled=True)
            st.metric('Tiempo', f'{elapsed:.3f}s')
    else:
        st.warning('Escribe un texto para traducir.')

st.divider()
st.subheader('Arquitectura del modelo')
col_a, col_b = st.columns(2)
with col_a:
    cfg = modelo.config
    st.markdown(f'''
    - **Tipo:** {cfg.model_type} (encoder-decoder)
    - **Capas encoder:** {cfg.encoder_layers}
    - **Capas decoder:** {cfg.decoder_layers}
    - **d_model:** {cfg.d_model}
    - **Cabezas atencion:** {cfg.encoder_attention_heads}
    - **FFN dim:** {cfg.encoder_ffn_dim}
    - **Vocabulario:** {cfg.vocab_size:,} tokens
    - **Parametros:** ~615M
    ''')
with col_b:
    st.code('''
Texto ES -> Tokenizer
    |
ENCODER (12 capas)
  self-attn + FFN + LayerNorm
    |
Hidden states (seq x 1024)
    | <- cross-attention
DECODER (12 capas)
  masked self-attn
  + cross-attn (Q=dec, K/V=enc)
  + FFN + LayerNorm
    |
Texto EN
    ''', language='text')
