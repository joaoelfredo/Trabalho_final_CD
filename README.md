# Detecção de Controle de PS5 com YOLOv8

## Descrição

Esse é o nosso projeto final da disciplina de Ciência de Dados. A ideia era treinar um modelo de
detecção de objetos (YOLO) para reconhecer uma classe que não faz parte das 80 categorias do COCO,
que é o conjunto em que o YOLO já vem pré-treinado.

A classe que escolhemos foi o controle do PlayStation 5 (o DualSense). Vale explicar o porquê: o
COCO até tem uma classe chamada `remote`, que é o controle de TV, mas não tem nada para controle de
videogame. Então o YOLO de fábrica não sabe o que é um controle de PS5 — foi exatamente isso que a
gente teve que ensinar pra ele, com treinamento em cima de um dataset próprio.

## Funcionalidades

- Treina um detector YOLOv8 para encontrar controles de PS5 em imagens.
- Avalia o modelo no conjunto de teste e mostra as métricas (mAP, precisão e recall).
- Roda a detecção em imagens novas, incluindo uma foto que tiramos nós mesmos.
- Salva as imagens já com as caixas e a confiança de cada detecção desenhadas.

## Tecnologias Utilizadas

- Python 3.12
- Ultralytics YOLOv8 (treino, validação e inferência)
- PyTorch com CUDA (treino rodou na GPU)
- Dataset montado e anotado no Roboflow
- Matplotlib e Pillow para mostrar as imagens com as caixas

O treino foi feito localmente numa NVIDIA RTX 4060 (8 GB), mas dá pra rodar do mesmo jeito no Google
Colab usando a GPU gratuita.

## Estrutura do Projeto

```
Trabalho_final_CD/
├── Trabalho_final.ipynb     # notebook com o passo a passo (treino, avaliação e inferência)
├── train_local.py           # script que treina e avalia direto pela linha de comando
├── infer_local.py           # script que roda a detecção em uma imagem
├── RELATORIO_TECNICO.md      # relatório técnico (para virar PDF)
├── README.md
├── README_SIMPLIFICADO.md    # versão curta, só com o necessário pra rodar
├── PROBLEMAS_ENCONTRADOS.md   # registro da revisão técnica e das correções feitas
├── README.roboflow.txt       # informações do dataset exportado do Roboflow
├── assets/                   # gráficos e imagens de resultado usados na documentação
├── fotoControleReal/         # a foto que tiramos para testar
└── dataset/
    ├── data.yaml             # configuração do dataset (nc=1, names=['ps5-controller'])
    ├── train/                # 996 imagens + labels
    ├── valid/                # 95 imagens + labels
    └── test/                 # 47 imagens + labels
```

A pasta `runs/`, que o YOLO cria com os pesos e os gráficos do treino, não está no repositório (fica
no `.gitignore`) porque é gerada automaticamente e é pesada. As figuras que a gente usa estão em
`assets/`.

## Resultados

Avaliação no conjunto de teste (47 imagens), com o modelo `yolov8s` treinado por 50 épocas:

| Métrica | Valor |
|---|---|
| mAP@0.5 | 0,993 |
| mAP@0.5:0.95 | 0,907 |
| Precisão | 1,000 |
| Recall | 0,945 |

Quando rodamos na foto que tiramos (um controle branco em cima da mesa, junto com outros objetos), o
modelo achou o controle com 69% de confiança. Num limiar mais baixo (`conf=0.25`) ele criava também
uma caixa errada englobando uma bolsa preta que estava ao lado; subindo o limiar pra 0.5 essa caixa
some e sobra só a detecção certa. A explicação mais detalhada está no relatório.

![Detecção na foto real](assets/pred_real.jpg)

## Como Executar

### Pré-requisitos

- Python 3.10 ou mais novo.
- De preferência uma GPU NVIDIA com CUDA (sem GPU funciona, mas o treino fica lento).
- O dataset já vem junto no repositório, na pasta `dataset/`.

### Instalação

```bash
git clone https://github.com/joaoelfredo/Trabalho_final_CD.git
cd Trabalho_final_CD
pip install ultralytics
```

Se você tem GPU NVIDIA e o comando acima instalou o PyTorch só de CPU, instale a versão com CUDA:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### Executando o Projeto

Treinar e já avaliar no teste:

```bash
python train_local.py
```

Rodar a detecção numa imagem (se não passar nada, usa a foto da pasta `fotoControleReal/`):

```bash
python infer_local.py
python infer_local.py caminho/para/sua_imagem.jpg
```

Quem preferir os comandos diretos do Ultralytics:

```bash
# treino
yolo detect train data=dataset/data.yaml model=yolov8s.pt epochs=50 imgsz=640 batch=16

# avaliação no teste
yolo detect val model=runs/detect/ps5_controller/weights/best.pt data=dataset/data.yaml split=test

# detecção em uma imagem
yolo detect predict model=runs/detect/ps5_controller/weights/best.pt source=sua_imagem.jpg conf=0.5
```

Os resultados (imagens com as caixas, gráficos e o `best.pt`) ficam dentro de `runs/detect/`.

Para rodar no Colab é a mesma coisa: abra o `Trabalho_final.ipynb`, ative a GPU em
*Ambiente de execução > Alterar o tipo de ambiente* e execute as células na ordem.

### Variáveis de Ambiente

O projeto não usa variáveis de ambiente. A única configuração fica no `dataset/data.yaml`, que aponta
os caminhos das imagens e o nome da classe.

## Integrantes

- João Elfredo
- Marcos Dias
<!-- adicione aqui os demais integrantes do grupo, se houver -->>

## Observações

- O dataset veio do Roboflow Universe (projeto `ps5-controller-detection`, licença CC BY 4.0) e tem
  1.138 imagens no total. Todas saíram de um mesmo vídeo, então têm pouca variação de fundo. Isso
  ajuda o modelo a acertar bem no teste, mas atrapalha quando aparece uma cena bem diferente — foi o
  que aconteceu no falso positivo da foto real.
- O `data.yaml` original do Roboflow vinha com os caminhos escritos como `../train/images`, que
  apontavam pra fora da pasta e davam erro. Trocamos para `train/images` e passou a funcionar tanto
  local quanto no Colab.
- O relatório técnico completo, com a análise dos gráficos e da matriz de confusão, está em
  `RELATORIO_TECNICO.md`.
