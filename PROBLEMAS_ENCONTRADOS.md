# Problemas Encontrados e Correções

## Resumo executivo

Durante a revisão do projeto foram encontrados 7 problemas. O mais grave era o notebook principal,
que ainda era um template genérico de pedra-papel-tesoura e não tinha relação nenhuma com o projeto
de detecção de controle de PS5 descrito no relatório. Os outros problemas eram de configuração
(caminhos do dataset quebrados, pastas duplicadas), de inconsistência entre os documentos e o que
foi realmente feito, e de placeholders não preenchidos.

Dos 7 problemas, 6 foram totalmente corrigidos e 1 ficou parcialmente resolvido (faltam dados que
só o grupo tem, como o nome de um terceiro integrante). Abaixo estão os detalhes de cada um.

## Tabela de problemas

| ID | Prioridade | Arquivo(s) afetado(s) | Impacto | Como foi identificado | Correção aplicada | Status |
|----|-----------|----------------------|---------|----------------------|-------------------|--------|
| P1 | Crítico | `Trabalho_final.ipynb` | O entregável principal do GitHub não correspondia ao projeto: baixava dataset de pedra-papel-tesoura, usava as classes Paper/Rock/Scissors, carregava pesos de outro modelo e fazia inferência em imagens erradas. Reprovaria a parte de "treinamento" e "documentação". | Leitura célula por célula do notebook, comparando com o `data.yaml` e o relatório. | Notebook reescrito do zero: carrega `dataset/data.yaml`, usa a classe `ps5-controller`, treina o `yolov8s`, valida no teste, mostra métricas e gráficos, e faz inferência na foto real e em imagens de teste. Textos em Markdown em linguagem natural. | Corrigido |
| P2 | Alto | `dataset/data.yaml` | Os caminhos `../train/images` apontavam para fora da pasta `dataset/` e davam erro ao rodar fora do Colab. | O treino local falhou ao procurar as imagens; conferimos o `data.yaml`. | Caminhos trocados de `../train/images` para `train/images` (e o mesmo para valid/test). Testado com `model.val()`: encontrou as 47 imagens de teste (mAP50 = 0,9926). | Corrigido |
| P3 | Médio | `train_local.py`, `infer_local.py` | O treino salvava em `runs/detect/runs/detect/ps5_controller`, com a pasta duplicada, dificultando achar os arquivos. | Notado no log do treino, no campo `save_dir`. | Removido o argumento `project="runs/detect"` dos scripts (o `runs_dir` do Ultralytics já é `runs`). Agora um treino novo salva em `runs/detect/ps5_controller`. | Corrigido |
| P4 | Alto | `README.md`, `RELATORIO_TECNICO.md` | A documentação dizia que o treino foi no Colab com `yolov8m`, mas na prática foi local, numa RTX 4060, com `yolov8s`. O relatório ainda se contradizia entre a Seção 1 e a 3.4. | Comparação entre os documentos e o que realmente foi executado. | README reescrito com o ambiente e o modelo corretos; relatório alinhado (Seção 1 e 3.4 agora dizem RTX 4060 + yolov8s). | Corrigido |
| P5 | Médio | `infer_local.py` | O script apontava para um caminho fixo do `best.pt`. Se o treino salvasse em outra pasta, quebrava. | Revisão do script após corrigir o P3. | Reescrito: procura sozinho o `best.pt` mais recente dentro de `runs/` e aceita o caminho da imagem por argumento. | Corrigido |
| P6 | Baixo | `dataset/data_local.yaml`, `.gitignore` | O arquivo tinha caminhos absolutos (`C:/Users/T-GAMER/...`) que só funcionavam nessa máquina. | Criado durante a depuração do P2; virou desnecessário depois da correção. | Arquivo removido (o `data.yaml` corrigido cobre os dois casos) e a referência tirada do `.gitignore`. | Corrigido |
| P7 | Baixo | `README.md`, `RELATORIO_TECNICO.md` | Placeholders não preenchidos (nomes, link do GitHub) deixariam a entrega com cara de incompleta. | Busca por padrões (`SEU-USUARIO`, `[Nome N]` etc.). | Link do GitHub preenchido com o remote real (`joaoelfredo/Trabalho_final_CD`); dois integrantes preenchidos (João Elfredo, pelo autor dos commits e do dataset, e Marcos Dias, pela config do git). | Parcialmente Corrigido |

## Placeholders: o que foi preenchido e o que ficou pendente

Preenchidos automaticamente a partir de dados do próprio projeto:

- `SEU-USUARIO` → `joaoelfredo` (veio do `git remote`: `https://github.com/joaoelfredo/Trabalho_final_CD`).
- Integrante 1 → João Elfredo (autor dos commits e dono do workspace `joao-elfredo` no Roboflow).
- Integrante 2 → Marcos Dias (nome configurado no git desta máquina).

Pendências que só o grupo pode resolver:

- Nome de um eventual terceiro (ou mais) integrante, caso o grupo tenha mais gente. No README ficou
  um comentário marcando o lugar.
- Conferir se o link do repositório está público antes da entrega no AVA.

Não foram encontrados `TODO`, `FIXME`, `URL_GITHUB` nem `TEXTO_EXEMPLO` no projeto.

## Revisão de humanização

O que foi reescrito para soar mais como texto de aluno e menos como texto gerado:

- `README.md` e `README_SIMPLIFICADO.md`: refeitos por inteiro, sem badges, sem emojis espalhados,
  com menos negrito e frases mais diretas.
- `RELATORIO_TECNICO.md`: a "Motivação técnica", a leitura das métricas (4.1), a explicação das
  métricas (4.2, que estava com cara de glossário) e o desempenho (6.2) foram reescritos em tom mais
  natural, tirando o excesso de negrito e as frases "perfeitas demais".
- `Trabalho_final.ipynb`: os textos em Markdown foram escritos em primeira pessoa do plural,
  explicando as decisões como o grupo faria, sem soar template.

Ainda dá pra melhorar (ficou anotado para o grupo passar a mão na própria voz): partes da Seção 3 do
relatório (metodologia) seguem mais formais e com bastante termo técnico em inglês em itálico
(*fine-tuning*, *background*, *trade-off*); isso é normal num relatório acadêmico, mas se quiserem
despistar mais, dá pra trocar parte por português.

## Relatório de consistência

Foi conferido se os arquivos batem entre si. Situação depois das correções:

| Item | README.md | README_SIMPLIFICADO.md | RELATORIO_TECNICO.md | Trabalho_final.ipynb | Scripts |
|------|-----------|------------------------|----------------------|----------------------|---------|
| Classe | ps5-controller | — | ps5-controller | ps5-controller | (data.yaml) |
| Modelo | yolov8s | yolov8s (via scripts) | yolov8s | yolov8s | yolov8s |
| Épocas / batch / imgsz | 50 / 16 / 640 | (via scripts) | 50 / 16 / 640 | 50 / 16 / 640 | 50 / 16 / 640 |
| Métricas no teste | 0,993 / 0,907 / 1,0 / 0,945 | — | 0,993 / 0,907 / 1,0 / 0,945 | mesmos valores citados | (geram os valores) |
| Caminho do dataset | dataset/data.yaml | dataset/data.yaml | dataset/data.yaml | dataset/data.yaml | dataset/data.yaml |
| Ambiente | RTX 4060 / Colab | local/Colab | RTX 4060 / Colab | RTX 4060 / Colab | device=0 |
| GitHub | joaoelfredo | — | joaoelfredo | joaoelfredo (clone) | — |

Observação sobre o `best.pt`: o modelo que já está treinado nesta máquina ficou na pasta antiga e
duplicada (de antes da correção do P3). Como a pasta `runs/` não vai pro GitHub (está no
`.gitignore`), quem clonar o projeto e rodar de novo vai gerar o `best.pt` já no caminho certo
(`runs/detect/ps5_controller/weights/best.pt`), que é o que a documentação cita. O `infer_local.py`
acha o arquivo sozinho de qualquer jeito.
