# N1 · Pipeline clássico de Processamento Digital de Imagens

Checkpoint 1 da AED, entregue em setembro de 2026. Este documento reúne o que era o README da N1.
O pipeline aqui descrito, sem aprendizado de máquina, virou na N2 a **linha de base** contra a qual
o detector treinado é comparado ([README](../README.md)).

- Notebook: [`notebooks/checkpoint1_pipeline_pdi.ipynb`](../notebooks/checkpoint1_pipeline_pdi.ipynb)
- Relatório técnico do PP1: [`relatorio_tecnico_parcial.pdf`](relatorio_tecnico_parcial.pdf)
- Diagrama da arquitetura: [`arquitetura.md`](arquitetura.md)
- Saídas: [`outputs/n1/`](../outputs/n1/README.md)

O pipeline recebe uma imagem de via, segmenta as placas de sinalização vertical e extrai contagem,
área, centroide, caixa envolvente e classe geométrica de cada uma.

---

## 1. O problema

O inventário e a fiscalização da sinalização vertical ainda são feitos por vistoria manual em
campo, um processo lento, amostral e difícil de auditar. A dificuldade técnica está em isolar a
placa de uma cena saturada (fachadas, vegetação, veículos), sob contraluz, sombra, desbotamento
e oclusão. A N1 resolve essa localização; a identificação do significado da placa ficou para a
N2, com aprendizado profundo.

## 2. Como rodar

No Google Colab, abra o notebook e use *Executar tudo* (`Ctrl+F9`); a execução completa leva
cerca de 25 minutos. Localmente, com o ambiente do [README](../README.md#como-executar-a-inferência):

```bash
jupyter lab notebooks/checkpoint1_pipeline_pdi.ipynb
```

A base é baixada na Seção 1, por um dos três caminhos descritos no README, em
[*Acesso à base*](../README.md#acesso-à-base). Na N1, o caminho C (pasta já baixada) é a variável
`PASTA_LOCAL`, preenchida na própria célula de configuração da Seção 1.

## 3. Dataset

Base [Placas de Trânsito BR](https://universe.roboflow.com/caios-workspace-01wh5/placas-de-transito-br-wq5tp/dataset/1)
(Roboflow Universe, *Public Domain*), cópia em resolução nativa da
[base original](https://universe.roboflow.com/stefano-tommasini-coelho-euf67/placas-de-transito-br).
São quadros de câmera veicular em rodovias brasileiras, anotados com os códigos do CONTRAN.

| Item | Valor |
|---|---|
| Imagens | 2.963 (train 2.073, valid 593, test 297) |
| Objetos anotados | 2.305, em 68 classes do CONTRAN |
| Dimensão | 1.270 × 636 px na mediana |
| Escala do objeto | placa mediana com cerca de 37 px de lado equivalente |
| Anotação | caixa delimitadora em YOLO; 990 imagens sem anotação ficam fora da avaliação |

**Critério de seleção.** Sinalização brasileira, porque cor, forma e proporção são definidas pelo
CONTRAN e permitem justificar cada parâmetro por norma. Cenas completas, e não recortes da placa.

**A base publicada estava esticada.** Todas as versões da base original aplicam *Resize to
640×640 (Stretch)* sobre imagens de 1.270 × 636, o que espreme a largura pela metade: placa
circular vira elipse deitada. Reexportamos sem o resize. Imagens e anotações são as mesmas, e o
efeito foi medido sem mudar uma linha do pipeline:

| Validação retida | Base esticada | Base nativa |
|---|---|---|
| Precisão | 0,137 | **0,236** |
| F1 | 0,146 | **0,201** |
| Falsos positivos | 278 | **159** |
| Formas ambíguas | 89,4% | **79,8%** |

**Dois tratamentos na leitura dos dados**, sem remover nada da base:

1. 5 rótulos vêm como polígono em vez de caixa; o `ler_rotulos` converte para a caixa envolvente.
2. A divisão entre ajuste e validação é por **trecho de gravação**, e não por imagem, para a
   mesma placa não aparecer nos dois lados. O quadro de validação mais próximo de um de ajuste
   está a 31 s.

## 4. O pipeline

```
imagem → redimensionar → corrigir iluminação → suavizar → mapa de evidência cromática
       → limiarizar → morfologia → contornos → descritores
```

| # | Etapa | Técnica |
|---|---|---|
| 1 | Entrada | Largura de 1.248 px, preservando a proporção |
| 2 | Iluminação | CLAHE no canal `L*` do LAB, que corrige a luz sem deslocar a matiz |
| 3 | Suavização | Gaussiano, antes de limiarizar, para o ruído não deslocar o limiar |
| 4 | Evidência de cor | Mapa escalar em HSV: proximidade das matizes normativas × saturação |
| 5 | Limiarização | Global, Otsu, Otsu restrito e adaptativa comparados; global adotada |
| 6 | Morfologia | Abertura, fechamento e preenchimento de buracos |
| 7 | Contornos | `findContours(RETR_EXTERNAL)` sobre a máscara, nunca sobre o Canny |
| 8 | Filtros | Área mínima e máxima, razão de aspecto, extensão e solidez |
| 9 | Descritores | Área, perímetro, centroide, circularidade, solidez, extensão e momentos de Hu |

As decisões por trás de cada etapa estão em [`arquitetura.md`](arquitetura.md#linha-de-base-o-pipeline-clássico-da-n1).

## 5. Parâmetros adotados

Nenhum valor foi escolhido por tentativa e erro. Os parâmetros têm três origens:

- **Escala do objeto:** os kernels saem do lado equivalente das placas anotadas.
- **Histograma:** as faixas de matiz e as portas de saturação saem dos pixels dentro das caixas
  anotadas, comparados com o fundo.
- **Busca em grade:** método de limiarização, corte e limites de área são escolhidos por F1
  numa amostra de ajuste, separada da amostra em que o desempenho é medido.

Duas regras de desempate foram declaradas antes de rodar, porque diferenças menores que 0,005
de F1 cabem no ruído de 250 imagens: uma faixa de cor só fica se ganhar do descarte por mais que
isso, e entre métodos empatados fica o mais simples. Os quatro métodos de limiarização empataram
(global 0,184, Otsu restrito 0,181, Otsu 0,180, adaptativa 0,179), e a global foi adotada.

Execução de 22/09/2026, semente 42, OpenCV 5.0.0, Python 3.14.4:

| Parâmetro | Valor | Origem |
|---|---|---|
| Largura de trabalho | 1.248 px | Resolução nativa da base |
| CLAHE (clip e grade) | 2,0 e 8×8 | Canal `L*` do LAB |
| Suavização | gaussiano 3×3 | `ímpar(0,10 × 19,2) = 3`, mais estreito que a orla da menor placa |
| Faixas de matiz | vermelho H 8 ± 6 e amarelo H 16 ± 6 | Medidas nas anotações, a partir das âncoras do CONTRAN |
| Portas de saturação | vermelho 100 e amarelo 120 | Estágio 0 da busca em grade |
| Faixas descartadas | azul e verde | Verde sem objetos suficientes; azul abaixo da margem de desempate |
| **Kernel de abertura** | **3×3** | `ímpar(0,10 × 19,2) = 3` |
| **Kernel de fechamento** | **9×9** | `ímpar(0,25 × 37,5) = 9` |
| Método de limiarização | global | Empate técnico entre os quatro, desempate pelo mais simples |
| **Limiar** | **96** | Estágio 1b da busca, entre 64, 96 e 128 |
| Limiar T de Otsu (diagnóstico) | média 80,1, de 37 a 138 | Recalculado por imagem; mostra a variação de iluminação |
| **Área mínima de contorno** | **479 px²** | Quantil 0,40 das placas anotadas × 0,45 de preenchimento |
| Área máxima de contorno | 12.887 px² | Quantil 0,95 das placas anotadas |
| Razão de aspecto, extensão, solidez | 0,35 a 2,85 · 0,35 · 0,70 | Rejeitam poste, vegetação e forma côncava |

A tabela é gerada pelo notebook em `outputs/n1/parametros_adotados.md`, e o registro completo,
lido pela N2, em `outputs/n1/parametros_adotados.json`.

## 6. Resultados

Medidos em 250 imagens de validação que não participaram de nenhuma escolha de parâmetro,
com casamento por IoU ≥ 0,30:

| Métrica | Valor |
|---|---|
| Precisão | 0,236 |
| Recall | 0,175 |
| F1 | 0,201 |
| F1 na amostra de ajuste | 0,193 |

O desempenho é baixo, e isso é informação: um detector puramente cromático é a linha de base
contra a qual o modelo treinado da N2 é comparado. O erro de contagem (0,87 objeto por imagem)
não serve de medida nesta base, porque 226 das 250 imagens têm exatamente uma placa anotada e
chutar sempre "1" erra só 0,12.

As evidências antes e depois estão em `outputs/n1/figuras/04_pipeline_*.jpg`: seis imagens
sorteadas com semente fixa entre as de validação, sem escolher casos favoráveis.

Na N2, a mesma linha de base foi medida de novo, no conjunto de teste da divisão por dia: F1 de
0,125 com IoU ≥ 0,30 e de 0,108 com IoU ≥ 0,50 (notebook da N2, Seção 5).

## 7. Divisão de tarefas da equipe na N1

| # | Integrante | Matrícula | Responsabilidade principal | Seções do notebook |
|---|---|---|---|---|
| 1 | Caio Henrique | 20241013700250 | Aquisição e curadoria do dataset, inventário e versionamento no Git | 1 e 2 |
| 2 | Fernanda Andrade | 20241013700048 | Pré-processamento: espaços de cor, iluminação, filtragem e histograma | 3.2 a 3.5 e 6.1 |
| 3 | Alisson Leonardo | 20241013700170 | Segmentação por cor, limiarização, morfologia e contornos | 3.6 a 3.8 e 6 |
| 4 | Vitor Manoel | 20241013700307 | Descritores geométricos, avaliação, figuras comparativas, relatório técnico e documentação | 3.8, 4, 7 e 8 |
| 5 | Luiz Antônio Cecilio Andrade | 20241013700374 | Arquitetura da solução, registro dos parâmetros, limitações e planejamento da 2ª Etapa | 9 a 11 |

A revisão de código é cruzada, para nenhuma parte depender de uma única pessoa.

## 8. Limitações conhecidas

1. **Anotação esparsa.** As cenas têm mais placas visíveis do que anotadas, e cada acerto numa
   placa não anotada conta como falso positivo. A precisão de 0,236 é um piso.
2. **Falso positivo de mesma cor.** Lanterna, carro vermelho, solo exposto e grama seca têm matiz
   e saturação de placa.
3. **Placa pequena limita o recall.** Um décimo das placas tem menos de 19 px de lado, mesmo na
   resolução nativa.
4. **Faixas descartadas.** Placas azuis e verdes não têm cobertura nesta execução.
5. **Círculo e octógono sob perspectiva** não se separam por descritor clássico; o código marca
   a forma como ambígua em vez de arbitrar.
6. **Corte fixo não é transferível.** Com outra câmera, o limiar de 96 precisa ser recalibrado.
7. **Sem significado da placa.** O pipeline entrega forma e posição, não a categoria.

Os delineadores (classe `Del`, um quarto dos objetos) não são placa pelo CONTRAN. Medimos o
efeito de excluí-los do gabarito: o F1 iria de 0,201 para 0,202, dentro da margem de desempate,
então o gabarito foi mantido inteiro.

## 9. O que veio depois (N2)

O detector treinado previsto aqui foi feito na N2. O pipeline clássico ficou como linha de base
comparativa. Ele não entrou como pré-processamento do modelo: o detector aprendeu com as imagens
cruas, e um CLAHE aplicado só na inferência mudaria a imagem que ele recebe. Escala e anotação
esparsa continuam sendo os limites principais, agora medidos no notebook da N2 (Seções 8 e 11).
