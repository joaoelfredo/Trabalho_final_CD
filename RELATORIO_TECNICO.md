# Detecção de Controle de PS5 (DualSense) com YOLOv8

### Relatório Técnico — Projeto 3 (Deep Learning / YOLO)
**Disciplina:** Ciência de Dados

> **Repositório do projeto (GitHub):** https://github.com/joaoelfredo/Trabalho_final_CD

**Integrantes:** João Elfredo, Marcos Dias
**Data:** Junho de 2026

---

## 1. Identificação

| Item | Descrição |
|---|---|
| **Título** | Detecção de Controle de PlayStation 5 (DualSense) com YOLOv8 |
| **Tarefa** | Detecção de objetos (object detection) de classe única |
| **Classe inédita** | `ps5-controller` (controle/gamepad do PlayStation 5) |
| **Framework** | Ultralytics YOLOv8 |
| **Ambiente de treino** | GPU local NVIDIA RTX 4060 (também executável no Google Colab) |
| **Repositório** | https://github.com/joaoelfredo/Trabalho_final_CD |

---

## 2. Introdução e Motivação

O objetivo deste projeto é treinar e avaliar um modelo de detecção de objetos baseado na
arquitetura **YOLO (You Only Look Once)**, capaz de localizar uma classe que **não pertence**
às 80 categorias padrão do dataset **COCO**, sobre o qual os modelos YOLO são pré-treinados.

A classe escolhida foi o **controle do PlayStation 5 (DualSense)**. Essa escolha atende
diretamente ao requisito de *classe inédita* do trabalho, pois:

- O COCO possui a classe `remote` (controle remoto de TV), mas **não possui** nenhuma categoria
  para *gamepads* / *joysticks* / controles de videogame. Portanto, o controle de PS5 é um
  objeto que o YOLO pré-treinado **não sabe reconhecer** sem treinamento adicional.
- É um objeto de geometria distinta (corpo simétrico, dois analógicos, gatilhos, *touchpad*),
  presente no cotidiano e fácil de capturar em imagens reais para a etapa de inferência prática.

> **Validação da classe inédita:** a lista oficial das 80 classes do COCO pode ser conferida em
> https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco8.yaml e na
> documentação do COCO. O termo "controle de videogame / gamepad" **não consta** nessa lista,
> confirmando a originalidade da tarefa.

### Motivação técnica
Detectar um controle de PS5 não é trivial: ele aparece em poses diferentes (visto de cima, de lado,
de frente), tem uma carcaça plástica que reflete a luz e muitas vezes está parcialmente coberto pela
mão de quem segura. Esses fatores tornam a tarefa um bom exercício de *fine-tuning*, ou seja, pegar
um modelo já treinado e adaptá-lo para reconhecer um objeto que ele nunca tinha visto.

---

## 3. Metodologia

### 3.1. Origem e descrição do dataset

| Atributo | Valor |
|---|---|
| **Fonte** | Roboflow Universe |
| **Projeto** | `joao-elfredo/ps5-controller-detection-ejkgv` (versão 1) |
| **URL** | https://universe.roboflow.com/joao-elfredo/ps5-controller-detection-ejkgv/dataset/1 |
| **Licença** | CC BY 4.0 |
| **Formato** | YOLOv8 (anotações `.txt` normalizadas + `data.yaml`) |
| **Total de imagens** | 1.138 |
| **Nº de classes (`nc`)** | 1 |
| **Nome da classe** | `ps5-controller` |
| **Data de exportação** | 12/06/2026 |

As imagens foram extraídas de uma gravação de vídeo (quadros nomeados `IMG_5659_mov-XXX`),
o que garante muitas variações de ângulo e iluminação do mesmo objeto, mas também representa
uma **limitação de diversidade** discutida na Seção 6.

### 3.2. Divisão em treino / validação / teste

A divisão já vinha definida no dataset exportado e foi mantida:

| Conjunto | Imagens | Proporção aproximada |
|---|---|---|
| Treino (`train`) | 996 | ~87,5% |
| Validação (`valid`) | 95 | ~8,3% |
| Teste (`test`) | 47 | ~4,1% |
| **Total** | **1.138** | 100% |

O conjunto de **treino** é usado no ajuste dos pesos; o de **validação** orienta a seleção do
melhor *checkpoint* (`best.pt`) e o monitoramento de *overfitting*; o de **teste** é reservado
para a avaliação final, sem influência no treinamento.

### 3.3. Pré-processamento e aumento de dados (data augmentation)

Aplicados no Roboflow durante a exportação do dataset:

**Pré-processamento (todas as imagens):**
- Redimensionamento para **640×640** pixels (modo *stretch*).

**Aumento de dados (3 versões por imagem original):**
- Rotação aleatória entre **−15° e +15°**;
- Ajuste de brilho aleatório entre **−15% e +15%**;
- Desfoque Gaussiano aleatório entre **0 e 2 pixels**.

Adicionalmente, durante o treinamento, o próprio Ultralytics aplica aumentos *on-the-fly*
(mosaic, flip horizontal, variação de HSV, etc.), conforme suas configurações padrão.

### 3.4. Modelo YOLO utilizado

Foi utilizado o **YOLOv8s** (variante *small*) da biblioteca Ultralytics, partindo dos pesos
pré-treinados no COCO (`yolov8s.pt`) e aplicando *transfer learning* / *fine-tuning* para a nova
classe. Para uma tarefa de **classe única** bem representada, o YOLOv8s oferece excelente
precisão com baixo custo computacional, treinando em poucos minutos em uma GPU de consumo
(NVIDIA RTX 4060, 8 GB).

> **Observação:** variantes maiores (`yolov8m`, `yolov8l`) tendem a oferecer ganho marginal neste
> problema de classe única, ao custo de mais memória de GPU e tempo de treino.

### 3.5. Hiperparâmetros principais

| Hiperparâmetro | Valor utilizado |
|---|---|
| Modelo base | `yolov8s.pt` |
| Épocas (`epochs`) | 50 |
| Tamanho da imagem (`imgsz`) | 640 |
| *Batch size* (`batch`) | 16 |
| *Device* | GPU CUDA (NVIDIA RTX 4060, 8 GB) |
| *Optimizer* | `auto` (AdamW/SGD selecionado pelo Ultralytics) |
| *Learning rate* inicial (`lr0`) | 0,01 (padrão) |
| *Learning rate* final (`lrf`) | 0,01 (padrão) |
| *Momentum* | 0,937 (padrão) |
| *Weight decay* | 0,0005 (padrão) |
| *Patience* (early stopping) | 20 |
| `close_mosaic` | 10 (mosaic desativado nas últimas 10 épocas) |
| *Seed* | 0 |

---

## 4. Análise de Resultados

As métricas abaixo foram obtidas com `model.val(..., split='test')` sobre as **47 imagens do
conjunto de teste**. Os gráficos correspondentes estão em `runs/detect/.../ps5_controller/` e
foram copiados para a pasta `assets/`.

### 4.1. Tabela de métricas (conjunto de teste)

| Métrica | Valor | O que mede |
|---|:---:|---|
| **Precision (B)** | **1,000** | Das detecções feitas, quantas estavam corretas (1 − falsos positivos). |
| **Recall (B)** | **0,945** | Dos controles reais, quantos foram detectados (1 − falsos negativos). |
| **mAP@0.5** | **0,993** | Precisão média com IoU ≥ 0,5 (limiar mais permissivo). |
| **mAP@0.5:0.95** | **0,907** | Precisão média sobre IoU de 0,5 a 0,95 (métrica mais rigorosa). |

Leitura dos resultados: os números ficaram bem altos. A precisão de 1,000 quer dizer que, nas
imagens de teste, o modelo não errou nenhuma detecção (nenhum falso positivo), e o recall de 0,945
indica que ele encontrou cerca de 94,5% dos controles que estavam anotados. O mAP@0.5 de 0,993
mostra que as detecções batem bem com os objetos reais, e o mAP@0.5:0.95 de 0,907 (que é uma
métrica mais exigente) indica que as caixas ficaram bem ajustadas ao controle.

Vale uma ressalva: como treino, validação e teste saíram todos do mesmo vídeo, as imagens são
parecidas entre si, então esses números provavelmente são otimistas. Num cenário mais variado o
desempenho tende a cair, como ficou claro na inferência com a foto real (Seção 4.4.1).

### 4.2. O que cada métrica significa

Para quem não está acostumado com as siglas: o mAP@0.5 é a métrica que mais se olha em detecção.
Ele considera uma caixa como acerto quando ela cobre pelo menos metade do objeto real (IoU de 0,5)
e tira a média desses acertos. Já o mAP@0.5:0.95 é mais duro, porque vai apertando essa exigência
de sobreposição até 0,95 — por isso ele é sempre menor e serve para medir se a caixa ficou bem
encaixada no objeto, não só mais ou menos em cima dele.

Precisão e recall andam meio que em sentidos opostos, dependendo do limiar de confiança que a gente
escolhe: subir o limiar deixa o modelo mais "cuidadoso" (erra menos, mas pode deixar passar alguns
controles), e abaixar faz o contrário. A curva F1 (Seção 4.3) ajuda a achar um meio-termo bom.

### 4.3. Gráficos de treinamento (gerados automaticamente)

O Ultralytics salva os seguintes artefatos em `runs/detect/ps5_controller/` (copiados também para
`assets/`):

- **`results.png`** — Curvas de evolução por época das *losses* (`box_loss`, `cls_loss`,
  `dfl_loss`) e das métricas (`precision`, `recall`, `mAP50`, `mAP50-95`).
  - *Interpretação esperada:* as *losses* de treino e validação devem **cair de forma suave** e
    estabilizar; as métricas devem **subir e saturar** em um patamar alto. Se a *loss* de
    validação subir enquanto a de treino cai, há indício de *overfitting*.
- **`confusion_matrix.png`** / **`confusion_matrix_normalized.png`** — Matriz de confusão.
  - *Interpretação:* com uma única classe, a matriz é 2×2 (`ps5-controller` × `background`). A
    diagonal principal (verdadeiros positivos) deve concentrar a maior parte das contagens.
    A célula `background → ps5-controller` representa **falsos positivos** (detectou controle onde
    não havia); a célula `ps5-controller → background` representa **falsos negativos** (deixou de
    detectar um controle real). Comente quantitativamente esses dois erros.
- **`P_curve.png`**, **`R_curve.png`**, **`PR_curve.png`**, **`F1_curve.png`** — curvas de
  Precision, Recall, Precision-Recall e F1 em função do limiar de confiança. A **área sob a curva
  PR** corresponde ao mAP@0.5. O pico da curva F1 indica o **limiar de confiança ótimo** para
  inferência.
- **`val_batch0_labels.jpg`** vs **`val_batch0_pred.jpg`** — comparação visual entre as anotações
  reais e as predições do modelo em um lote de validação.

### 4.4. Inferência prática

#### 4.4.1. Foto real capturada pelo grupo

O modelo foi aplicado a uma fotografia original (`fotoControleReal/controle_real.jpeg`),
capturada pelo grupo em um cenário totalmente distinto do dataset: um controle DualSense branco
sobre uma mesa de madeira, ao lado de uma caneta marcador e uma bolsa preta de câmera.

**Resultado (limiar `conf=0,25`):**

| Detecção | Classe | Confiança | Avaliação |
|---|---|:---:|---|
| #1 | `ps5-controller` | **0,69** | ✅ Verdadeiro positivo — controle localizado corretamente |
| #2 | `ps5-controller` | **0,31** | ❌ Falso positivo — caixa larga sobre o controle + bolsa preta |

**Análise crítica:** o modelo **generalizou bem** para um ambiente novo, identificando o controle
real com 69% de confiança e *bounding box* bem ajustada — resultado relevante por se tratar de
dados completamente fora do domínio de treino. Contudo, gerou **um falso positivo de baixa
confiança (0,31)**, uma caixa imprecisa que abrangia o controle e a bolsa de câmera escura. Esse
erro é coerente com a principal limitação do dataset (Seção 6): treinado a partir de um único
vídeo, o modelo teve pouca exposição a objetos distratores e fundos variados.

Ao elevar o **limiar de confiança para `conf=0,5`**, o falso positivo é eliminado, restando apenas
a detecção correta do controle (0,69). Isso ilustra na prática o *trade-off* Precision × Recall:
um limiar mais alto aumenta a precisão ao custo de eventual perda de detecções legítimas.
Para esta aplicação, `conf` entre 0,4 e 0,5 mostrou-se um bom ponto de operação.

> **Figuras sugeridas:** `assets/pred_real_conf025.jpg` (com o falso positivo) e
> `assets/pred_real.jpg` (limpa, com `conf=0,5`), lado a lado, para evidenciar o efeito do limiar.

#### 4.4.2. Conjunto de teste

O modelo também foi aplicado a amostras de `dataset/test/images` (dados não vistos no treino),
detectando os controles com alta confiança e caixas precisas, em linha com as métricas
quantitativas da Seção 4.1. A figura `assets/pred_teste.jpg` exemplifica uma predição no conjunto
de teste.

---

## 5. Tecnologias e Ferramentas

- **Python 3**
- **Ultralytics YOLOv8** — treinamento, validação e inferência
- **PyTorch** — backend de Deep Learning (com aceleração CUDA)
- **Roboflow** — origem, anotação e pré-processamento do dataset
- **Google Colab / GPU local** — ambiente de execução (treino realizado em GPU NVIDIA RTX 4060)
- **CUDA 12.4** — aceleração do treino na GPU
- **Matplotlib / Pillow (PIL)** — visualização e desenho das *bounding boxes*
- **OpenCV** (via Ultralytics) — manipulação de imagens

---

## 6. Conclusão

### 6.1. Desafios encontrados
- **Classe inédita por construção:** por não existir no COCO, o gamepad exigiu *fine-tuning* a
  partir dos pesos pré-treinados — o modelo não tinha conhecimento prévio do objeto.
- **Dataset originado de um único vídeo:** as 1.138 imagens derivam de gravações do mesmo
  controle (quadros `IMG_5659_mov-XXX`). Isso favorece o aprendizado, mas **reduz a diversidade**
  (mesmo objeto, fundos parecidos), podendo gerar métricas de teste otimistas e menor
  generalização para controles de cores/modelos diferentes.
- **Configuração inicial do notebook:** o template base vinha com `epochs=1`, insuficiente para
  convergência; foi necessário ajustar os hiperparâmetros para um treino efetivo.

### 6.2. Desempenho do modelo
No conjunto de teste os números foram bons (mAP@0.5 = 0,993; mAP@0.5:0.95 = 0,907; precisão = 1,000;
recall = 0,945), o que já era esperado por ser uma única classe e por as imagens serem parecidas.
O teste mais honesto foi a foto que tiramos: ali o modelo se saiu bem ao achar o controle (0,69 de
confiança), mas também mostrou sua fraqueza ao inventar um falso positivo numa cena com outros
objetos. Subir o limiar de confiança para 0,5 já resolveu esse erro na prática, mas ele deixa claro
que o modelo precisaria de mais variedade de imagens para ser realmente confiável fora do dataset.

### 6.3. Melhorias futuras
- **Ampliar a diversidade do dataset:** capturar controles de cores diferentes (branco, preto,
  edições especiais), em múltiplos ambientes, com diferentes usuários e iluminações.
- **Adicionar negativos reais:** incluir imagens com objetos parecidos (controle de Xbox, controle
  de TV, mouse) para reduzir falsos positivos.
- **Treinar por mais épocas** e usar *early stopping* com base no mAP de validação.
- **Avaliar variantes do modelo** (`yolov8s`, `yolov8l`) para medir o *trade-off*
  precisão × velocidade.
- **Quantização/exportação** (ONNX, TensorRT) para inferência em tempo real em *edge devices*.

---

## 7. Sugestões de Figuras para o Relatório

| Figura | Arquivo (já gerado) | Onde inserir |
|---|---|---|
| Curvas de treino | `assets/results.png` | Seção 4.3 |
| Matriz de confusão (normalizada) | `assets/confusion_matrix_normalized.png` | Seção 4.3 |
| Matriz de confusão (teste) | `assets/confusion_matrix_test.png` | Seção 4.3 |
| Predição no conjunto de teste | `assets/pred_teste.jpg` | Seção 4.4.2 |
| Inferência na foto real (conf=0,25, com falso positivo) | `assets/pred_real_conf025.jpg` | Seção 4.4.1 |
| Inferência na foto real (conf=0,5, limpa) | `assets/pred_real.jpg` | Seção 4.4.1 |

---

## 8. Referências

- Jocher, G. et al. *Ultralytics YOLOv8*. https://docs.ultralytics.com
- Lin, T.-Y. et al. *Microsoft COCO: Common Objects in Context*. ECCV, 2014.
- Roboflow Universe — *ps5-controller-detection*.
  https://universe.roboflow.com/joao-elfredo/ps5-controller-detection-ejkgv/dataset/1
- Redmon, J. et al. *You Only Look Once: Unified, Real-Time Object Detection*. CVPR, 2016.
