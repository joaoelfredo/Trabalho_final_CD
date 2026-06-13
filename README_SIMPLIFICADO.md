# Como Rodar o Projeto

Guia rápido para treinar o modelo e testar a detecção de controle de PS5.

## 1. Instalar Dependências

```bash
pip install ultralytics
```

Se você tem GPU NVIDIA e o PyTorch instalado veio só de CPU, instale a versão com CUDA:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Pra conferir se a GPU foi reconhecida:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Tem que imprimir `True`. Se imprimir `False`, o treino vai usar a CPU (funciona, só demora bem mais).

## 2. Configurar Ambiente

Não precisa configurar nada. O dataset já está na pasta `dataset/` e o `dataset/data.yaml` já aponta
os caminhos certos.

## 3. Executar

Treinar o modelo e avaliar no conjunto de teste:

```bash
python train_local.py
```

São 50 épocas. Numa RTX 4060 leva uns poucos minutos; na CPU pode levar bastante.

Depois de treinar, rodar a detecção na foto que já vem no projeto:

```bash
python infer_local.py
```

Para testar com outra imagem sua:

```bash
python infer_local.py caminho/para/imagem.jpg
```

## 4. Acessar Sistema

Não tem interface web nem servidor. O resultado é a imagem com as caixas desenhadas, salva dentro de
`runs/detect/`. O caminho exato aparece no final da execução do `infer_local.py`. É só abrir essa
imagem para ver o que o modelo detectou.

As métricas (mAP, precisão e recall) aparecem no terminal logo depois do treino.

## Problemas Comuns

- **`torch.cuda.is_available()` retorna False mesmo com GPU NVIDIA.**
  O PyTorch instalado é a versão de CPU. Reinstale com o índice CUDA:
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`.

- **Erro de memória da GPU (out of memory) no treino.**
  Diminua o batch. Em `train_local.py` troque `batch=16` por `batch=8` (ou `4`).

- **"Nenhum best.pt encontrado em runs/" ao rodar o infer_local.py.**
  É porque o treino ainda não foi feito. Rode `python train_local.py` antes.

- **Erro de imagem/label não encontrada no treino.**
  Confira se os caminhos no `dataset/data.yaml` estão como `train/images`, `valid/images` e
  `test/images` (e não `../train/images`).

- **O modelo não detecta nada na sua foto.**
  Abaixe o limiar de confiança: `python infer_local.py sua_imagem.jpg` usa 0.5 por padrão; para
  testar com um valor menor, use o comando do Ultralytics com `conf=0.25`.
