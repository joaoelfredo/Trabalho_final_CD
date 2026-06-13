"""Roda o modelo treinado em uma imagem e mostra o que foi detectado.

Uso: python infer_local.py [caminho_da_imagem]
Se nenhum caminho for passado, usa a foto do grupo em fotoControleReal/.
Procura sozinho o best.pt mais recente dentro de runs/.
"""
import glob
import os
import sys

from ultralytics import YOLO

# acha o best.pt mais recente (independente da subpasta onde o treino salvou)
pesos = glob.glob("runs/**/weights/best.pt", recursive=True)
if not pesos:
    raise SystemExit("Nenhum best.pt encontrado em runs/. Rode train_local.py primeiro.")
melhor = max(pesos, key=os.path.getmtime)

foto = sys.argv[1] if len(sys.argv) > 1 else "fotoControleReal/controle_real.jpeg"

model = YOLO(melhor)
res = model.predict(foto, conf=0.5, save=True, name="infer_real")[0]

print(f"\nModelo: {melhor}")
print(f"Imagem: {foto}")
print(f"Deteccoes: {len(res.boxes)}")
for i, box in enumerate(res.boxes, 1):
    print(f"  {i}. {model.names[int(box.cls)]} - confianca {float(box.conf):.2f}")
print(f"Resultado salvo em: {res.save_dir}")
