import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import sacrebleu
import pandas as pd
import matplotlib.pyplot as plt
import time, warnings, os
warnings.filterwarnings('ignore')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {DEVICE}')

MODEL_NAME = 'facebook/nllb-200-distilled-600M'
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()
print('Modelo cargado')

# Leer FLORES-200 desde archivos locales
devtest_dir = 'data/flores200_dataset/devtest'
print(f'Leyendo FLORES-200 desde {devtest_dir}...')

with open(f'{devtest_dir}/spa_Latn.devtest', encoding='utf-8') as f:
    oraciones_es = [l.strip() for l in f if l.strip()]
with open(f'{devtest_dir}/eng_Latn.devtest', encoding='utf-8') as f:
    referencias_en = [l.strip() for l in f if l.strip()]

print(f'Oraciones disponibles: {len(oraciones_es)}')
print(f'Ejemplo ES: {oraciones_es[0]}')
print(f'Ejemplo EN: {referencias_en[0]}')

N = 50
oraciones_es = oraciones_es[:N]
referencias_en = referencias_en[:N]

print(f'\nTraduciendo {N} oraciones ES->EN...')
tokenizer.src_lang = 'spa_Latn'
eng_id = tokenizer.convert_tokens_to_ids('eng_Latn')

traducciones = []
tiempos = []

for i, oracion in enumerate(oraciones_es):
    inputs = tokenizer(oracion, return_tensors='pt', padding=True).to(DEVICE)
    start = time.time()
    with torch.no_grad():
        output = model.generate(**inputs, forced_bos_token_id=eng_id, max_length=200, num_beams=4)
    tiempos.append(time.time() - start)
    trad = tokenizer.batch_decode(output, skip_special_tokens=True)[0]
    traducciones.append(trad)
    if (i+1) % 10 == 0:
        print(f'  {i+1}/{N} completadas')

resultado = sacrebleu.corpus_bleu(traducciones, [referencias_en])
print(f'\nBLEU score ES->EN: {resultado.score:.2f}')
print(f'Tiempo promedio: {sum(tiempos)/len(tiempos):.3f}s por oracion')

print('\n=== EJEMPLOS ===')
for i in range(5):
    print(f'\n[{i+1}]')
    print(f'  ES:   {oraciones_es[i]}')
    print(f'  NLLB: {traducciones[i]}')
    print(f'  REF:  {referencias_en[i]}')

os.makedirs('results', exist_ok=True)
df_res = pd.DataFrame({'original_es': oraciones_es, 'traduccion_nllb': traducciones, 'referencia_en': referencias_en, 'tiempo_s': tiempos})
df_res.to_csv('results/evaluacion_flores200.csv', index=False)
print(f'\nGuardado en results/evaluacion_flores200.csv')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(['NLLB-600M'], [resultado.score], color='steelblue')
axes[0].set_ylim(0, 100)
axes[0].set_ylabel('BLEU Score')
axes[0].set_title(f'BLEU ES->EN FLORES-200 (N={N})')
axes[0].axhline(y=resultado.score, color='red', linestyle='--', label=f'BLEU={resultado.score:.2f}')
axes[0].legend()
axes[1].hist(tiempos, bins=15, color='orange', edgecolor='black')
axes[1].set_xlabel('Tiempo (s)')
axes[1].set_ylabel('Frecuencia')
axes[1].set_title('Distribucion tiempos de inferencia')
plt.tight_layout()
plt.savefig('results/evaluacion_resultados.png', dpi=150)
plt.close()
print('Graficos guardados en results/')
