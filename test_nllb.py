from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch, time

print('🔄 Descargando NLLB-200 distilled 600M (~2.5GB)...')
print('   La primera vez tarda 3-5 minutos.\n')

model_name = 'facebook/nllb-200-distilled-600M'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to('cuda')

print(f'✅ Modelo cargado en GPU')
print(f'   Parámetros: {sum(p.numel() for p in model.parameters())/1e6:.1f}M')

# Traducir español → inglés
texto_es = 'Hola, soy un estudiante colombiano y estoy aprendiendo sobre redes neuronales.'
tokenizer.src_lang = 'spa_Latn'

inputs = tokenizer(texto_es, return_tensors='pt').to('cuda')

start = time.time()
output = model.generate(
    **inputs,
    forced_bos_token_id=tokenizer.convert_tokens_to_ids('eng_Latn'),
    max_length=100
)
elapsed = time.time() - start

traduccion = tokenizer.batch_decode(output, skip_special_tokens=True)[0]

print(f'\n📥 Original (ES): {texto_es}')
print(f'📤 Traducción (EN): {traduccion}')
print(f'⏱️  Tiempo: {elapsed:.2f}s')
