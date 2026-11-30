# Sistema Inteligente de Detecção e Classificação de Placas de Trânsito

AED / Projeto Integrador · CDI1021 Visão Computacional (2026/2)
Pontifícia Universidade Católica de Goiás · Escola Politécnica e de Artes · Ciência de Dados e Inteligência Artificial
Prof. Welington Júlio Dias Rodrigues

**Equipe:** Caio Henrique · Fernanda Andrade · Alisson Leonardo · Vitor Manoel · Luiz Antônio Cecilio Andrade

O sistema recebe uma foto de câmera veicular e devolve as placas de trânsito que aparecem nela:
onde está cada uma e qual é, pelo código do CONTRAN. A decisão é de um detector treinado (YOLO26s).
O pipeline clássico de Processamento Digital de Imagens da primeira etapa, que decide por cor e
forma, ficou como linha de base: é contra ele que o ganho do modelo é medido.

![Saída do sistema em quatro imagens de teste sorteadas](outputs/n2/figuras/14_inferencia_exemplos.jpg)

*Saída do sistema em quatro imagens de teste sorteadas, que o modelo nunca viu no treino, com as
placas previstas e as anotadas no título de cada uma.*

---

## Resultados

Medidos no teste: 403 imagens de dois dias de captura (10/10 e 11/10), com 263 placas anotadas,
que não participaram de nenhuma escolha. O limiar de confiança do modelo (0,41) foi fixado antes,
na validação. Linha de base e modelo são medidos com o mesmo gabarito e o mesmo critério de acerto.

| | Linha de base clássica (N1) | Modelo (YOLO26s) |
|---|---|---|
| Placas encontradas, IoU ≥ 0,50 | 31 de 263 | **229 de 263** |
| Detecções sem placa anotada | 282 | 150 |
| F1 de detecção, IoU ≥ 0,50 | 0,108 | **0,713** |
| F1 exigindo também a classe certa | não classifica | **0,639** |
| mAP50 · mAP50-95 | não se aplica | **0,736 · 0,478** |
| Tempo por imagem na CPU (mediana) | 148 ms | 513 ms |
| Tempo por imagem numa GPU T4 (só a rede) | não usa GPU | 28,5 ms |

- **O teste confirmou a validação:** o mAP50 na validação era 0,770.
- **A precisão medida (0,604) é um piso.** A base deixou muitas placas sem anotação: numa amostra
  de 54 detecções "sem placa anotada" do teste, 49 eram placas reais.
- **O ganho justifica o custo:** o modelo é cerca de 3,5 vezes mais lento na CPU e encontra 7 vezes
  mais placas; numa GPU, passa de 30 imagens por segundo.
- **Vazamento verificado:** 5 placas do teste e da validação também aparecem no treino; sem elas, o
  F1 com a classe certa vai de 0,639 para 0,636.

---

## Como executar a inferência

Precisa de Python 3.10 ou superior. A instalação traz o PyTorch, algumas centenas de MB, e leva
alguns minutos na primeira vez. Não precisa de GPU.

```bash
git clone https://github.com/CaioHenri99/aed-visao-placas-transito.git
cd aed-visao-placas-transito

python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

python inferir.py caminho/da/foto.jpg                 # uma imagem
python inferir.py pasta_de_fotos/ --saida resultados  # todas as imagens de uma pasta
python inferir.py caminho/do/video.mp4                # um vídeo, quadro a quadro
```

O modelo treinado já vem no repositório (`modelos/modelo_n2.pt`, 20 MB), junto com o limiar
escolhido na validação (`modelos/modelo_n2.json`). Para cada imagem, ou cada quadro de vídeo, o
script passa por cinco etapas:

1. **Entrada:** lê a imagem (JPG, PNG, BMP ou WebP) ou o quadro do vídeo (MP4, AVI, MOV, MKV).
2. **Pré-processamento:** o mesmo da validação no treino: *letterbox* para 1.280 px, RGB, 0 a 1.
3. **Modelo:** o YOLO26s devolve os candidatos, cada um com caixa, classe e confiança.
4. **Pós-processamento:** descarta os candidatos abaixo do limiar, leva as caixas de volta à
   imagem original e troca o número da classe pelo código e pela descrição do CONTRAN.
5. **Saída:** imprime as placas e grava, na pasta de saída (`saida_inferencia/` por padrão), a
   imagem ou o vídeo com as caixas desenhadas e um JSON.

```
$ python inferir.py captura_2023-10-10_17-29-24_png.rf.b80e265d20f80a4d38bb7a881b00c232.jpg
Modelo modelo_n2.pt | entrada de 1280 px | limiar de confiança 0.41

captura_2023-10-10_17-29-24_png.rf.b80e265d20f80a4d38bb7a881b00c232.jpg: 1 placa(s) em 2057 ms
  R-19         0.86  caixa (540, 424, 560, 445)  Velocidade máxima permitida
```

A caixa vem em pixels da imagem original (x0, y0, x1, y1). A primeira imagem demora uns 2 s, por
causa da carga do modelo; as seguintes, cerca de 0,35 s cada numa CPU de notebook.

| Opção | Efeito |
|---|---|
| `--saida PASTA` | Onde gravar as imagens e os vídeos anotados e os JSON |
| `--limiar 0.25` | Outro limiar de confiança (o padrão é o da validação, 0,41) |
| `--a-cada 3` | Em vídeo, roda o modelo num quadro a cada 3; os do meio repetem as últimas caixas |
| `--sem-arquivos` | Só imprime, sem gravar nada |
| `--modelo ARQ.pt` | Outro peso treinado |

---

## Como reproduzir o projeto

Tudo sai de dois notebooks: o da N1, com o pipeline clássico, e o da N2, com a divisão dos dados,
a linha de base, o treino, o diagnóstico e a inferência. As saídas de cada um ficam em
`outputs/n1/` e `outputs/n2/`, e já estão versionadas: dá para ler os resultados sem rodar nada.

### Acesso à base

A base é a [Placas de Trânsito BR](https://universe.roboflow.com/caios-workspace-01wh5/placas-de-transito-br-wq5tp/dataset/1)
(Roboflow Universe, *Public Domain*), em resolução nativa. As imagens não ficam no repositório: a
Seção 1 de cada notebook baixa a base por um de três caminhos, e basta um funcionar.

| Caminho | Como usar |
|---|---|
| A. SDK do Roboflow | O padrão. O notebook pede a chave gratuita da API (em `roboflow.com`, *Settings → API Keys*) |
| B. Link direto | Em *Download Dataset → YOLOv8 → show download code*, copie a URL para `URL_DOWNLOAD_DIRETO` |
| C. Pasta local | Aponte para uma pasta com a base já baixada: na N2, pela variável de ambiente `AED_PASTA_LOCAL`; na N1, pela variável `PASTA_LOCAL` da Seção 1 |

Para não digitar a chave a cada execução, defina-a como variável de ambiente. Ela nunca é gravada
em arquivo:

```bash
export ROBOFLOW_API_KEY="sua-chave"                                 # Linux/macOS
$env:ROBOFLOW_API_KEY = "sua-chave"                                 # Windows PowerShell

export AED_PASTA_LOCAL="/caminho/para/Placas-de-Transito-BR-1"      # caminho C, Linux/macOS
$env:AED_PASTA_LOCAL = "C:\caminho\para\Placas-de-Transito-BR-1"    # caminho C, Windows PowerShell
```

### Notebook da N2: treino e avaliação

**No Google Colab, com GPU,** o notebook treina o modelo de novo:

1. Abra [`notebooks/checkpoint2_modelo.ipynb`](notebooks/checkpoint2_modelo.ipynb) no Colab e
   escolha *Ambiente de execução → Alterar o tipo de ambiente de execução → GPU* (T4).
2. *Executar tudo* (`Ctrl+F9`). Logo no início, a Seção 0 pede acesso ao Google Drive, onde o
   treino é salvo, e a Seção 1 pede a chave do Roboflow. Depois disso, o resto roda sozinho.
3. A Seção 7 treina o nano (cerca de 25 min numa T4) e o small (cerca de 35 min). Se a sessão cair,
   basta rodar de novo: o treino retoma do último *checkpoint*.
4. No fim, as curvas vão para `outputs/n2/treino/` e o peso escolhido para `modelos/modelo_n2.pt`.
   No Colab, uma cópia fica em `MyDrive/aed_visao_n2/para_o_repositorio/`, na mesma estrutura do
   repositório.

**Sem GPU, o notebook roda inteiro mesmo assim:** a Seção 7 pula o treino, e as Seções 8 a 10 usam
o modelo que já está no repositório. Na sua máquina, com o ambiente da seção anterior:

```bash
jupyter lab notebooks/checkpoint2_modelo.ipynb
```

e *Run → Run All Cells*. Na CPU, a execução completa leva de 25 a 40 minutos. Testado a partir de um
clone limpo: gera as mesmas saídas que estão versionadas.

### Notebook da N1: pipeline clássico

[`notebooks/checkpoint1_pipeline_pdi.ipynb`](notebooks/checkpoint1_pipeline_pdi.ipynb) roda da
mesma forma, no Colab ou local, em cerca de 25 minutos, e não precisa de GPU. Ele grava os
parâmetros congelados que a N2 usa para medir a linha de base. Detalhes em
[`docs/pipeline_classico_n1.md`](docs/pipeline_classico_n1.md).

---

## Como o sistema foi construído

| Etapa | Decisão | Onde está |
|---|---|---|
| Divisão dos dados | Por dia de captura, e não por imagem: os 8 dias de gravação vão inteiros para treino (5 dias, 2.161 imagens), validação (28/09, 399) ou teste (10/10 e 11/10, 403). A divisão do Roboflow foi descartada porque punha em conjuntos diferentes fotos tiradas com até 3 s de diferença | N2, Seção 2 |
| Classes | 26 códigos de placa com pelo menos 10 exemplos no treino, mais `outra_placa`, que junta 41 classes raras. O delineador (`Del`) saiu, porque só foi anotado em metade dos dias | N2, Seção 3 |
| Linha de base | O pipeline da N1, com os parâmetros congelados e conferido imagem por imagem contra a N1, medido no teste com o mesmo gabarito do modelo | N2, Seção 5 |
| Aumento de dados | Sem espelhamento, que trocaria curva à direita por curva à esquerda; brilho, saturação e escala tirados de medições nas placas do treino | N2, Seção 6 |
| Modelo | YOLO26 nano e small a 1.280 px, a partir dos pesos do COCO. Pela regra fixada antes do treino, o small só ficaria se ganhasse 0,02 de mAP50 na validação; ganhou 0,147 | N2, Seção 7 |
| Diagnóstico | Curvas de treino e validação, limiar de confiança escolhido na validação, matriz de confusão e inspeção dos erros | N2, Seção 8 |
| Teste | Usado uma vez: comparação com a linha de base, mAP, desempenho por dia e por classe, vazamento e custo | N2, Seção 9 |
| Vazamento | Além da divisão por dia, a cena em volta de cada placa de validação e teste foi comparada com as do treino (SIFT e RANSAC, 44 mil pares), e os pares mais parecidos foram revistos a olho | N2, Seção 9.4 |

A arquitetura completa, com o diagrama do sistema final e o da linha de base, está em
[`docs/arquitetura.md`](docs/arquitetura.md).

---

## Limitações

1. **Anotação esparsa.** Muitas placas reais da base não foram anotadas, e a precisão medida é um
   piso.
2. **Placas pequenas.** Abaixo de 25 px de lado, o acerto cai de 76% para 60% (validação).
3. **Classes raras e parecidas.** Losangos amarelos de pista (`A-21e`, `A-22`, `A-42a`) se
   confundem entre si, e `outra_placa` tem o pior recall (0,48 no teste).
4. **Domínio único.** Uma câmera, de dia, nas estradas e cidades da serra gaúcha. Noite, chuva e
   outra câmera não foram medidas.
5. **Treino curto.** 20 épocas por modelo, pelo prazo; a comparação entre nano e small pode ter
   favorecido o small.
6. **Vazamento pequeno.** 5 placas repetidas entre treino e teste, sem efeito mensurável.

Cada uma está medida no notebook da N2 (Seções 8, 9 e 11).

---

## Estrutura do repositório

```
aed-visao-placas-transito/
├── README.md
├── requirements.txt
├── inferir.py                         # pipeline de inferência: imagem ou vídeo -> placas
├── notebooks/
│   ├── checkpoint1_pipeline_pdi.ipynb # N1: pipeline clássico (linha de base)
│   └── checkpoint2_modelo.ipynb       # N2: divisão, linha de base, treino, diagnóstico, inferência
├── modelos/                           # modelo treinado (ficha em modelos/README.md)
│   ├── modelo_n2.pt                   # pesos do YOLO26s
│   └── modelo_n2.json                 # classes e limiar de confiança escolhido na validação
├── outputs/                           # gerado pelos notebooks e versionado
│   ├── n1/                            # N1 (índice em outputs/n1/README.md)
│   │   └── figuras/
│   └── n2/                            # N2 (índice em outputs/n2/README.md)
│       ├── treino/                    # curvas, configuração e escolha de cada treino
│       └── figuras/
├── docs/
│   ├── arquitetura.md                 # diagramas do sistema final e da linha de base
│   ├── arquitetura_pipeline.png       # diagrama da linha de base, gerado pelo notebook da N1
│   ├── pipeline_classico_n1.md        # a N1 em detalhe: dataset, pipeline, parâmetros, resultados
│   ├── relatorio_tecnico_parcial.pdf  # relatório técnico do PP1
│   ├── relatorio_tecnico_final.pdf    # relatório técnico do PP2
│   └── referencias/                   # enunciado e proposta da 1ª Etapa
├── data/                              # não versionado: os notebooks baixam a base aqui
└── .github/workflows/validar.yml      # CI: notebooks íntegros, script compila, sem chave de API
```

---

## Documentação

| Documento | Para quê |
|---|---|
| [`docs/arquitetura.md`](docs/arquitetura.md) | Como as partes do sistema se ligam, do dado à saída |
| [`modelos/README.md`](modelos/README.md) | Ficha do modelo: arquitetura, dados, treino, métricas, limitações e licença |
| [`outputs/n2/README.md`](outputs/n2/README.md) | O que é cada tabela e figura da N2, e qual seção a gera |
| [`outputs/n1/README.md`](outputs/n1/README.md) | O mesmo para a N1 |
| [`docs/pipeline_classico_n1.md`](docs/pipeline_classico_n1.md) | A N1 em detalhe, incluindo a divisão de tarefas daquela etapa |
| [`docs/relatorio_tecnico_final.pdf`](docs/relatorio_tecnico_final.pdf) | Relatório técnico do PP2: dados, linha de base, modelo, resultados no teste e limitações |
| [`docs/relatorio_tecnico_parcial.pdf`](docs/relatorio_tecnico_parcial.pdf) | Relatório técnico do PP1 |

---

## Equipe

| Integrante | Matrícula | Papel na N2 | Seções do notebook da N2 |
|---|---|---|---|
| Caio Henrique | 20241013700250 | Dados e integração: aquisição da base, divisão por dia sem vazamento, busca da mesma placa em dias diferentes, versionamento do repositório e demonstração | 1, 2 e 9.4 |
| Fernanda Andrade | 20241013700048 | Preparação para o treino: classes e desbalanceamento, base no formato do YOLO e aumento de dados medido nas placas | 3, 4 e 6 |
| Alisson Leonardo | 20241013700170 | Avaliação: linha de base clássica no teste, comparação com o modelo, resultado por dia e por classe, e custo | 5 e 9 |
| Vitor Manoel | 20241013700307 | Diagnóstico e documentação: curvas de treino, limiar de confiança, matriz de confusão e erros na validação; relatório técnico final | 8 |
| Luiz Antônio Cecilio Andrade | 20241013700374 | Modelo e inferência: arquitetura e regra de escolha, treino, pipeline de inferência (`inferir.py`) e limitações | 7, 10 e 11 |

Cada integrante apresenta a própria parte no vídeo de defesa. A divisão de tarefas da N1 está em
[`docs/pipeline_classico_n1.md`](docs/pipeline_classico_n1.md#7-divisão-de-tarefas-da-equipe-na-n1).

---

## Licenças e ética

- **Dados:** a base Placas de Trânsito BR é *Public Domain*. As imagens não são redistribuídas: os
  notebooks baixam da fonte, e `data/` fica fora do Git. Imagens de via podem conter pessoas e
  placas de veículo (LGPD); fotos próprias da equipe seriam anonimizadas antes de publicadas.
- **Modelo:** parte de pesos do Ultralytics YOLO, distribuídos sob a licença AGPL-3.0, que também
  vale para o peso derivado em `modelos/`.
