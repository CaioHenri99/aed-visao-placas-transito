# Arquitetura da solução

O sistema tem duas partes: o **detector treinado** da N2, que é a solução entregue, e o **pipeline
clássico** da N1, que ficou como linha de base. Os dois recebem a mesma foto de câmera veicular e
são medidos com o mesmo gabarito, o que permite dizer quanto o modelo ganha.

---

## O sistema final: detector treinado (N2)

```mermaid
flowchart TD
    subgraph DADOS["1 · DADOS"]
        A1["Base Placas de Trânsito BR<br/>2.963 imagens · 68 classes<br/>resolução nativa"]
        A2["Divisão por dia de captura<br/>treino: 5 dias · validação: 28/09<br/>teste: 10/10 e 11/10"]
        A3["Base no formato do YOLO<br/>26 placas + outra_placa<br/>sem o delineador · 10% de fundo no treino"]
        A1 --> A2 --> A3
    end

    subgraph TREINO["2 · TREINO (Colab, GPU T4)"]
        B1["YOLO26 nano e small<br/>pesos do COCO · 1.280 px<br/>aumento de dados medido nas placas"]
        B2["Regra de escolha, fixada antes<br/>small só se ganhar 0,02 de mAP50"]
        B3["modelos/modelo_n2.pt<br/>YOLO26s"]
        B1 --> B2 --> B3
    end

    subgraph AVAL["3 · AVALIAÇÃO"]
        C1["Validação<br/>limiar de confiança 0,41<br/>matriz de confusão"]
        C2["Teste, usado uma vez<br/>mAP50 0,736 · F1 0,713"]
        C3["Verificação de vazamento<br/>mesma placa em dias diferentes"]
        C1 --> C2 --> C3
    end

    subgraph INF["4 · INFERÊNCIA (inferir.py)"]
        D1["Entrada<br/>foto ou quadro de vídeo"]
        D2["Pré-processamento<br/>letterbox para 1.280 px · RGB · 0 a 1"]
        D3["Modelo<br/>YOLO26s, ponta a ponta, sem NMS"]
        D4["Pós-processamento<br/>limiar 0,41 · caixa na imagem original<br/>código e descrição do CONTRAN"]
        D5["Saída<br/>placas · imagem ou vídeo anotado · JSON"]
        D1 --> D2 --> D3 --> D4 --> D5
    end

    BASE["Linha de base: pipeline clássico da N1<br/>parâmetros congelados · F1 0,108 no teste"]

    A3 --> B1
    B3 --> C1
    B3 --> D3
    BASE -.->|"mesmo gabarito, mesmo casamento por IoU"| C2

    style BASE fill:#fdf6ec,stroke:#e08214,stroke-dasharray: 3 3
```

| Componente | Onde está |
|---|---|
| Divisão por dia e base do YOLO | Notebook da N2, Seções 2 a 4 |
| Linha de base medida no teste | Notebook da N2, Seção 5 |
| Aumento de dados | Notebook da N2, Seção 6 |
| Treino e escolha do tamanho | Notebook da N2, Seção 7 |
| Diagnóstico e limiar de confiança | Notebook da N2, Seção 8 |
| Teste, comparação, vazamento e custo | Notebook da N2, Seção 9 |
| Pipeline de inferência | [`inferir.py`](../inferir.py): `ler_imagem`, `preprocessar`, `executar_modelo`, `posprocessar`, `desenhar` |
| Modelo e limiar | [`modelos/`](../modelos/README.md) |

### O que mudou em relação ao plano da N1

Na N1, a previsão era usar a IA numa segunda etapa, sobre as regiões recortadas pelo pipeline
clássico, que continuaria como pré e pós-processamento. Na N2, o detector passou a olhar a cena
inteira, numa etapa só. Num desenho em duas etapas, o modelo só veria as placas que o clássico
encontrasse, e ele encontra 31 das 263 do teste: o recall do sistema ficaria preso ao da linha de
base.

| Papel previsto na N1 para o pipeline clássico | O que aconteceu na N2 |
|---|---|
| Pré-processamento do detector (redimensionamento e CLAHE) | Não usado. O detector aprendeu com as imagens cruas, e um CLAHE só na inferência mudaria a imagem que ele recebe |
| Pós-processamento das caixas (filtro por área e descritores) | Não usado. O YOLO26 já entrega uma caixa por placa |
| Linha de base | Usado, com o mesmo protocolo: é contra ela que o ganho é medido |

---

## Linha de base: o pipeline clássico da N1

A versão em imagem, com os valores de parâmetro da última execução, é gerada pela Seção 9 do
notebook da N1 em [`arquitetura_pipeline.png`](arquitetura_pipeline.png). O detalhamento da N1
está em [`pipeline_classico_n1.md`](pipeline_classico_n1.md).

```mermaid
flowchart TD
    subgraph AQ["1 · AQUISIÇÃO"]
        A1["Dataset Roboflow<br/>placas-de-transito-br-wq5tp v1<br/>resolução nativa"]
        A2["Inventário automático<br/>2.963 imagens · 68 classes"]
        A3["Anotações YOLO<br/>escala real do objeto"]
        A1 --> A2 --> A3
    end

    subgraph PRE["2 · PRÉ-PROCESSAMENTO"]
        B1["Redimensionar<br/>largura = 1.248 px · INTER_AREA"]
        B2["CLAHE no canal L* do LAB<br/>corrige luminância sem deslocar a matiz"]
        B3["Suavização gaussiana 3×3<br/>kernel derivado da escala da placa"]
        B1 --> B2 --> B3
    end

    subgraph SEG["3 · SEGMENTAÇÃO"]
        C1["Mapa de evidência cromática<br/>HSV · faixas medidas nas anotações<br/>portas de saturação escolhidas por métrica"]
        C2["Limiarização global, limiar = 96<br/>quatro métodos comparados, empate técnico"]
        C3["Abertura 3×3 → fechamento 9×9<br/>→ preenchimento de buracos"]
        C1 --> C2 --> C3
    end

    subgraph EXT["4 · EXTRAÇÃO"]
        D1["findContours<br/>RETR_EXTERNAL"]
        D2["Filtros<br/>área de 479 a 12.887 px²<br/>aspecto · extensão · solidez"]
        D3["Descritores geométricos<br/>e classificação de forma"]
        D1 --> D2 --> D3
    end

    subgraph OUT["5 · SAÍDA DO CHECKPOINT 1"]
        E1["Contagem · área<br/>centroide · caixa envolvente"]
        E2["Classe geométrica<br/>circular · losango · triangular · retangular · octogonal"]
        E3["ROI normalizada<br/>+ CSV de descritores"]
        E1 --> E2 --> E3
    end

    CANNY["Sobel e Canny<br/>só evidência visual, fora da contagem"]

    A3 --> B1
    B3 --> C1
    C3 --> D1
    D3 --> E1
    B3 -.-> CANNY

    style CANNY fill:#fdf6ec,stroke:#e08214,stroke-dasharray: 3 3
```

### Decisões que o diagrama registra

**A cor vira um canal contínuo antes da limiarização.** Em vez de recortar faixas de HSV com
bordas rígidas, o pipeline calcula para cada pixel o quanto ele se parece com a cor de uma
placa, de 0 a 255. A decisão de corte fica com a limiarização, que olha a imagem inteira.

**O método de limiarização saiu de uma comparação.** Global, Otsu, Otsu restrito e adaptativa
foram medidos na mesma amostra de ajuste e empataram dentro de 0,005 de F1. A regra de
desempate, definida antes de rodar, é ficar com o mais simples: por isso o global, com limiar
96. O limiar T de Otsu de cada imagem continua sendo calculado, só como diagnóstico de
iluminação.

**O fechamento é a operação crítica da morfologia.** A placa de regulamentação é uma orla
vermelha em volta de um miolo branco, e o mapa de cor enxerga o anel, não o disco. Sem o
fechamento, dimensionado pelo tamanho real das placas, o `findContours` devolveria um anel
fino, com área e centroide errados.

**Sobel e Canny ficam num ramo lateral.** Uma borda fechada de um pixel tem dois lados, e o
`findContours` encontraria um contorno por dentro e outro por fora do mesmo objeto, dobrando a
contagem. Os contornos saem sempre da máscara morfológica preenchida.

**As faixas de cor são medidas, não fixadas à mão.** A norma dá só as âncoras (vermelho,
amarelo, verde e azul). A Seção 5.0 do notebook mede a matiz das placas anotadas, forma as
faixas em torno das âncoras e descarta as que não têm placas suficientes, como o verde. Depois,
a busca em grade escolhe a porta de saturação de cada faixa e pode descartar uma faixa inteira;
foi o que aconteceu com o azul, que capturava céu e quase nenhuma placa.

**O filtro de área tem duas pontas.** O mínimo remove ruído; o máximo remove fachada, toldo e
vegetação fotografados de perto, que passam pelos filtros de forma por serem convexos. Os dois
saem da distribuição de áreas das placas anotadas.
