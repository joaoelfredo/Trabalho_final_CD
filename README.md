# Detecção de Controle de PS5 com YOLOv8

Projeto final de Ciência de Dados. Treinamos um modelo YOLOv8 para detectar o controle do PlayStation 5 (DualSense) — uma classe que não existe no COCO, o dataset padrão do YOLO.

**Integrantes:** João Elfredo · Marcos Dias · Rafael Silva

---

## Resultados

| Métrica | Valor |
|---|---|
| Precisão | 1,000 |
| Recall | 0,945 |
| mAP@0.5 | 0,993 |
| mAP@0.5:0.95 | 0,907 |

| Foto real (conf=0.25) | Foto real (conf=0.5) |
|---|---|
| ![conf025](assets/pred_real_conf025.jpg) | ![conf05](assets/pred_real.jpg) |

Com `conf=0.25` o modelo gera um falso positivo na bolsa preta. Com `conf=0.5` fica só a detecção correta do controle.

---

## Como Executar

### 1. Clonar e instalar

```bash
git clone https://github.com/joaoelfredo/Trabalho_final_CD.git
cd Trabalho_final_CD
pip install ultralytics
```

Se o PyTorch veio sem suporte a GPU, instale a versão com CUDA:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 2. Verificar se a GPU foi reconhecida

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Tem que imprimir `True`. Se imprimir `False`, o treino vai rodar na CPU — funciona, só demora mais.

### 3. Treinar e avaliar

```bash
python train_local.py
```

Roda 50 épocas e mostra as métricas no terminal ao final. Numa RTX 4060 leva alguns minutos.

### 4. Testar a detecção em uma imagem

```bash
python infer_local.py                        # usa a foto do grupo
python infer_local.py caminho/imagem.jpg     # usa outra imagem qualquer
```

A imagem com as caixas desenhadas é salva em `runs/detect/` — o caminho exato aparece no terminal.

---

## Problemas Comuns

**GPU não reconhecida mesmo tendo placa NVIDIA.**
Reinstale o PyTorch com CUDA: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`

**Erro de memória da GPU durante o treino.**
Abra `train_local.py` e troque `batch=16` por `batch=8` ou `batch=4`.

**"Nenhum best.pt encontrado" ao rodar o `infer_local.py`.**
O treino ainda não foi feito. Rode `python train_local.py` primeiro.

**O modelo não detecta nada na imagem.**
Tente um limiar menor: abra `infer_local.py` e troque `conf=0.5` por `conf=0.25`.