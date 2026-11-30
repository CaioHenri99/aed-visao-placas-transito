# Roteiro de defesa do PP2

Para a equipe gravar o vídeo de apresentação e defesa do PP2. São duas partes: o **roteiro do
vídeo**, bloco a bloco, com o que aparece na tela e a fala de cada integrante, e as **respostas às
cinco perguntas** que a banca faz em quase toda defesa, na versão completa. Cada resposta tem uma versão curta, para falar em uns 30
segundos, os números que a sustentam, onde está a evidência no notebook
[`checkpoint2_modelo.ipynb`](../notebooks/checkpoint2_modelo.ipynb) e as perguntas que costumam
vir em seguida. Todos os números foram conferidos nas saídas do repositório em 30/11/2026.

O modelo final é o da N2: YOLO26s, 20 épocas, limiar de confiança 0,41. O escopo foi congelado em
27/11, e nada aqui depende de treinar de novo.

## Os números para ter de cor

| O quê | Valor |
|---|---|
| mAP50 · mAP50-95 no teste | **0,736 · 0,478** (validação: 0,770 · 0,443) |
| Placas encontradas no teste | **229 de 263**; com a classe certa, **205 de 263** |
| F1 de detecção no teste, IoU ≥ 0,50 | **0,713** (linha de base clássica: **0,108**) |
| F1 exigindo a classe certa | 0,639 |
| Tempo por imagem na CPU | linha de base 148 ms, modelo 513 ms |
| Tempo por imagem numa GPU T4 | 28,5 ms, só a rede |
| Placas repetidas entre treino e teste | 5 de 517 (efeito no F1: 0,639 para 0,636) |

---

# Parte 1 · Roteiro do vídeo

A apresentação e a defesa são um vídeo gravado, sem parte ao vivo. Cada integrante grava o próprio
bloco, com a voz sobre os slides, e um integrante junta tudo na ordem. O vídeo tem uns 18 minutos.
A divisão segue o que cada um fez na N1, para cada pessoa explicar o assunto que conhece melhor.

| # | Bloco | Quem | Duração |
|---|---|---|---|
| 1 | Abertura, o problema e os dados sem vazamento | **Caio** | 3 min |
| 2 | Classes, aumento de dados e o que o modelo recebe | **Fernanda** | 3 min |
| 3 | Arquitetura, treino e pipeline de inferência | **Luiz** | 2,5 min |
| 4 | Diagnóstico: como o modelo aprende e onde erra | **Vitor** | 3 min |
| 5 | Resultado no teste contra a linha de base, e o custo | **Alisson** | 3 min |
| 6 | Demonstração do sistema funcionando | **Caio** | 2 min |
| 7 | Limitações e conclusão | **Luiz** | 1,5 min |

Tempo de cada um: Caio 5 min; Luiz 4 min; Fernanda, Vitor e Alisson 3 min cada.

As falas abaixo foram escritas para leitura em voz alta, num ritmo calmo, com os números por extenso
do jeito que se fala. Os tempos são aproximados. As figuras citadas estão em `outputs/n2/figuras/`
e vão direto para os slides.

### As cinco perguntas da banca, respondidas no vídeo

Como não há conversa depois, o vídeo responde sozinho às cinco perguntas que a banca costuma fazer:

| Pergunta | Onde o vídeo responde |
|---|---|
| 1. Qual o mAP, e o que significa na prática? | Bloco 5, a partir de 0:45 |
| 2. Qual era a linha de base? O ganho justifica o custo? | Bloco 5, do início a 1:45 e de 2:15 ao fim |
| 3. Em que condição o sistema falha? | Bloco 4, de 1:25 ao fim, e bloco 7 |
| 4. Por que essa arquitetura, e não uma menor? | Bloco 3, de 0:45 a 1:35 |
| 5. Como garantiram que não houve vazamento? | Bloco 1, de 1:10 ao fim |

## Bloco 1 · Caio · Abertura, o problema e os dados sem vazamento (3 min)

| Tempo | Na tela | Fala |
|---|---|---|
| 0:00 | Capa: título, disciplina, professor e os cinco nomes | "Olá. Somos a equipe do Sistema Inteligente de Detecção e Classificação de Placas de Trânsito, da disciplina de Visão Computacional da PUC Goiás: Alisson, Caio, Fernanda, Luiz e Vitor. Eu sou o Caio e começo pelo problema e pelos dados." |
| 0:20 | Uma foto da base com placas marcadas | "O inventário da sinalização de trânsito ainda é feito por vistoria manual, um processo lento e difícil de auditar. O nosso sistema recebe uma foto de câmera veicular e devolve cada placa que aparece nela: onde ela está e qual é, pelo código do CONTRAN. Na primeira etapa, a decisão era por regras de cor e forma. Nesta, é de um detector treinado." |
| 0:50 | A base: números principais | "Usamos a base Placas de Trânsito BR: duas mil novecentas e sessenta e três imagens de câmera veicular, gravadas em oito dias, com sessenta e oito tipos de placa anotados." |
| 1:10 | Figura 01, os pares de fotos quase iguais | "A base já vinha separada em treino, validação e teste, mas foto a foto. Os oito dias e cento e trinta e dois dos cento e noventa trechos de gravação ficaram misturados entre os conjuntos. Achamos vinte e oito pares de fotos quase iguais, tiradas com até três segundos de diferença, uma num conjunto e outra no outro, como estas. Avaliar o modelo assim mediria memória, e não generalização. Por isso, descartamos essa divisão." |
| 2:00 | Figura 02, a linha do tempo das duas divisões | "A nossa divisão é por dia de gravação: cada dia vai inteiro para um conjunto. O treino fica com cinco dias; a validação, com o dia vinte e oito de setembro; e o teste, com os dias dez e onze de outubro, quatrocentas e três imagens que o modelo nunca vê no treino." |
| 2:30 | Figura 12, a mesma placa em dois dias | "Ainda assim, a mesma placa poderia aparecer em dois dias, se o carro passou pela mesma estrada. Comparamos a cena em volta de cada placa de validação e teste com as do treino e achamos cinco placas repetidas, em dois lugares, como este trevo. Tirando essas placas, o resultado muda menos de um centésimo. Agora, a Fernanda mostra como os dados foram preparados para o modelo." |

## Bloco 2 · Fernanda · Classes, aumento de dados e o que o modelo recebe (3 min)

| Tempo | Na tela | Fala |
|---|---|---|
| 0:00 | Título do bloco | "Eu sou a Fernanda. Vou mostrar quais placas o modelo aprende, como aumentamos os dados e o que o modelo recebe de entrada." |
| 0:10 | Figura 03, objetos por classe | "Primeiro, as classes. O delineador, a seta preta e amarela das curvas, saiu do modelo: ele só foi anotado nos quatro primeiros dias, e o modelo aprenderia o mesmo objeto como placa num dia e como fundo no outro. Das sessenta e sete classes restantes, quarenta e uma têm menos de dez exemplos no treino. Com tão pouco, o modelo não aprende, e não dá para medir; então elas viraram uma classe só, outra placa. Ficaram vinte e sete classes. E o desbalanceamento é forte: a placa de velocidade máxima tem vinte e duas vezes mais exemplos que a menor das classes que ficaram." |
| 1:00 | Figura 04, por que não espelhar | "Depois, o aumento de dados, que cria variações das fotos durante o treino. A regra foi usar só variações que acontecem na estrada de verdade, medidas nas próprias placas do treino. Espelhar a imagem, um padrão comum, ficou de fora: uma placa de curva à direita espelhada vira uma curva à esquerda, com o rótulo errado. Brilho e saturação variam até o que medimos nas placas mais escuras e mais apagadas da base, a placa na sombra ou desbotada pelo sol. E a escala reduz a placa típica de quarenta e dois para uns vinte e um pixels, o tamanho das placas mais distantes que existem na base." |
| 2:10 | A entrada do modelo: 1.280 contra 640 pixels | "Por fim, o que o modelo recebe. A imagem entra com mil duzentos e oitenta pixels de largura, e não com os seiscentos e quarenta do padrão: em seiscentos e quarenta, a placa típica cairia para vinte e um pixels, e as menores ficariam com menos de dez. E a correção de iluminação da primeira etapa, o CLAHE, não entra: o modelo aprendeu com as imagens como elas são, e mudar a iluminação só na hora de usar mudaria o que ele vê. Agora, o Luiz apresenta o modelo." |

## Bloco 3 · Luiz · Arquitetura, treino e pipeline de inferência (2,5 min)

| Tempo | Na tela | Fala |
|---|---|---|
| 0:00 | Título do bloco | "Eu sou o Luiz. Vou mostrar qual modelo treinamos, por que esse e não um menor, e como ele é usado." |
| 0:10 | O YOLO26 e a transferência de aprendizado | "Usamos o YOLO26, a versão mais nova da família YOLO, do Ultralytics. Ele localiza e classifica as placas numa passada só e já entrega uma caixa por placa, sem a etapa extra de remover caixas repetidas que as versões anteriores precisavam. O treino parte de pesos já treinados no conjunto COCO, porque pouco mais de mil imagens anotadas não bastariam para treinar do zero." |
| 0:45 | Tabela nano contra small | "Por que esse tamanho, e não um menor? Treinamos dois: o nano, com dois milhões e meio de parâmetros, e o small, com dez milhões, com a mesma configuração, vinte épocas cada, no Google Colab. Antes de treinar, fixamos a regra: o small só ficaria se ganhasse pelo menos dois centésimos de mAP50 na validação. Ganhou quase quinze: zero vírgula setenta e sete contra zero vírgula sessenta e dois. O preço é velocidade: o small leva vinte e oito milissegundos por imagem numa placa de vídeo, contra nove do nano, e ainda passa de trinta imagens por segundo. Uma ressalva: com só vinte épocas, o orçamento curto pode ter favorecido o small, que aprende mais depressa." |
| 1:35 | Figura 13, o pipeline em cinco etapas | "Na hora de usar, o pipeline tem cinco etapas, todas no arquivo inferir ponto py: a entrada, que pode ser foto ou vídeo; o pré-processamento, que a Fernanda mostrou; o modelo; o pós-processamento, que descarta o que tem confiança abaixo de zero vírgula quarenta e um, leva cada caixa de volta à imagem original e troca o número da classe pelo código e pelo nome da placa no CONTRAN; e a saída, com a imagem marcada e um arquivo com os resultados. Tudo roda com um comando, mesmo sem placa de vídeo. Agora, o Vitor mostra o que o diagnóstico do modelo revelou." |

## Bloco 4 · Vitor · Diagnóstico: como o modelo aprende e onde erra (3 min)

| Tempo | Na tela | Fala |
|---|---|---|
| 0:00 | Título do bloco | "Eu sou o Vitor. Vou mostrar como o modelo aprendeu e, principalmente, onde ele erra." |
| 0:10 | Figura 05, curvas de treino | "Estas são as curvas de treino. Em azul, o treino; em laranja, a validação, com fotos de um dia que o modelo não usa para aprender. Em vinte épocas, a validação não piora: o mAP50 do small sobe até o fim, de zero vírgula sessenta e seis na época dez para zero vírgula setenta e sete na vinte. A distância entre as curvas cresce, que é o começo da memorização, mas sem o modelo piorar no que não viu." |
| 0:50 | Figura 06, o limiar de confiança | "O modelo dá uma confiança para cada placa, e é preciso um corte. Escolhemos o corte na validação, onde o acerto, exigindo também o tipo certo de placa, é máximo: zero vírgula quarenta e um. O resultado quase não muda entre zero vírgula vinte e zero vírgula sessenta, então não depende de ajuste fino. Esse corte vai sem mudança para o teste." |
| 1:25 | Figuras 07 e 08, matriz de confusão e erros | "Esta é a matriz de confusão da validação. A diagonal são os acertos: das duzentas e cinquenta e quatro placas, cento e oitenta e três saem com o tipo certo. Só dezenove são trocadas por outra placa, e são trocas que fazem sentido: placas da mesma forma e da mesma cor, que só diferem no desenho do meio, como estes losangos amarelos de pista. O erro principal é outro: cinquenta e duas placas não são encontradas, e são as pequenas. A placa perdida típica tem vinte e sete pixels de lado, contra quarenta e um das encontradas; abaixo de vinte e cinco pixels, o acerto cai de setenta e seis para sessenta por cento." |
| 2:20 | Figura 09, os alarmes falsos da validação | "E muitos erros não são erros. Abrimos uma por uma as quarenta e cinco detecções em lugares sem placa anotada: trinta e cinco são placas de verdade, que a base deixou de anotar, como estas. Então a precisão que medimos é um piso, e não o valor real. Com isso, o Alisson compara o modelo com o pipeline clássico no teste." |

## Bloco 5 · Alisson · Resultado no teste contra a linha de base, e o custo (3 min)

| Tempo | Na tela | Fala |
|---|---|---|
| 0:00 | Título do bloco | "Eu sou o Alisson. Vou mostrar o resultado no teste, contra o pipeline clássico, e quanto isso custa." |
| 0:10 | A linha de base: o pipeline da N1 | "A linha de base é o pipeline clássico da primeira etapa, sem mudar nada: cor, forma, limiarização e morfologia, com os parâmetros congelados naquela entrega. Antes de medir, conferimos que ele reproduz a primeira etapa imagem por imagem: duzentas e cinquenta de duzentas e cinquenta iguais. E a comparação é justa: as mesmas quatrocentas e três fotos de teste, o mesmo gabarito e o mesmo critério de acerto." |
| 0:45 | Tabela modelo contra linha de base | "O resultado. Das duzentas e sessenta e três placas do teste, o pipeline clássico encontra trinta e uma; o modelo, duzentas e vinte e nove. O F1, que equilibra acertos e alarmes falsos, vai de zero vírgula onze para zero vírgula setenta e um. O mAP50 do modelo no teste é zero vírgula setenta e quatro, perto do que a validação previa, zero vírgula setenta e sete. Na prática: de cada dez placas na estrada, o sistema encontra cerca de nove e diz corretamente qual é em cerca de oito." |
| 1:45 | Figura 11, alarmes falsos do teste | "Como o Vitor mostrou, a precisão é um piso. No teste, abrimos cinquenta e quatro detecções em lugares sem placa anotada: quarenta e nove eram placas reais, muitas delas placas de velocidade máxima bem legíveis." |
| 2:15 | O custo: tempo, tamanho e treino | "E o custo? Num computador comum, sem placa de vídeo, o modelo leva meio segundo por imagem, contra um sétimo de segundo do clássico: três vezes e meia mais lento. Numa placa de vídeo, cai para vinte e oito milésimos de segundo, mais de trinta imagens por segundo. O arquivo do modelo tem vinte megabytes, e o treino levou cerca de uma hora de placa de vídeo gratuita no Colab. Em troca, o sistema encontra sete vezes mais placas. O ganho justifica o custo. Agora, o sistema funcionando." |

## Bloco 6 · Caio · Demonstração do sistema funcionando (2 min)

O texto e a sequência de telas deste bloco estão na seção [Demonstração](#demonstração), mais
abaixo, em *Roteiro da gravação*: o Caio grava a tela rodando o sistema em 12 fotos dos dias de
teste e narra por cima. Antes da tabela da demonstração, uma frase de abertura:

> "Eu sou o Caio de novo. Agora, o sistema funcionando, em doze fotos que o modelo nunca viu."

## Bloco 7 · Luiz · Limitações e conclusão (1,5 min)

| Tempo | Na tela | Fala |
|---|---|---|
| 0:00 | As seis limitações | "Para fechar, os limites do sistema, que preferimos mostrar a esconder. A base deixou muitas placas sem anotação, então a precisão medida é um piso. Placas pequenas e distantes ainda escapam. Placas raras de desenho parecido se confundem. Tudo foi gravado por uma câmera só, de dia, numa região: à noite, na chuva ou com outra câmera, o desempenho não foi medido. O treino foi curto, de vinte épocas. E há um vazamento pequeno, de cinco placas, medido e sem efeito no resultado." |
| 0:50 | O que faríamos com mais tempo | "Com mais tempo, anotaríamos as placas que faltam na base, treinaríamos por mais épocas e testaríamos com fotos de outra câmera e de outra cidade." |
| 1:05 | Slide final: o resultado principal e o endereço do repositório | "Em resumo: avaliado em dias que nunca viu, o detector treinado encontra duzentas e vinte e nove das duzentas e sessenta e três placas, contra trinta e uma do pipeline clássico, com um custo que cabe num computador comum. O código, o modelo e todos os resultados estão no repositório do projeto. Obrigado." |

## Como gravar e montar o vídeo

1. **Um arquivo de slides só, compartilhado.** Cada um monta os slides do próprio bloco no mesmo
   modelo visual, com as figuras de `outputs/n2/figuras/` em tamanho grande.
2. **Cada um grava o próprio bloco.** Slides em tela cheia e a voz por cima, com a gravação de
   apresentação do PowerPoint ou com o OBS Studio, que é gratuito. Use fone com microfone, num
   lugar silencioso, e regrave o trecho que sair errado: ninguém vê os cortes.
3. **Mandem os arquivos com o número do bloco no nome**, por exemplo `bloco3_luiz.mp4`, em MP4.
4. **Um integrante junta os sete blocos na ordem**, num editor simples, como o Clipchamp, que já
   vem no Windows. Sugestão: o Caio, que grava a demonstração.
5. **Antes de entregar, assistam inteiro e confiram:**
   - a duração total, perto de 18 minutos;
   - o volume parecido entre os blocos;
   - as figuras legíveis em tela cheia;
   - nada pessoal na tela: chave da API, e-mail, caminhos de pasta com nome, notificações.

**Se houver limite de tempo menor que 18 minutos**, corte nesta ordem: as curvas de treino, no
bloco 4 (de 0:10 a 0:50); o detalhe de brilho, saturação e escala, no bloco 2 (fica só o "não
espelhar"); e a figura dos alarmes falsos do teste, no bloco 5 (de 1:45 a 2:15). A Parte 2 tem a
versão completa de cada resposta, caso alguém precise dela.

---

# Parte 2 · Respostas às perguntas da banca

O vídeo já responde a cada uma (Parte 1). Aqui está a versão completa, com os números de apoio e
as perguntas que costumam vir em seguida, para quem for gravar o bloco e para o caso de a banca
perguntar algo depois.

## 1. Qual o mAP do modelo, e o que esse número significa na prática?

**Resposta curta.** No teste, que são 403 imagens de dois dias que o modelo nunca viu, o mAP50 é
0,736 e o mAP50-95 é 0,478. Na prática, com o limiar de confiança que fixamos na validação, o
sistema encontra 229 das 263 placas e acerta o tipo de 205. De cada 10 placas na estrada, ele
localiza cerca de 9 e identifica cerca de 8. Na validação o mAP50 era 0,770, então o teste
confirmou o que a validação previa.

**Números de apoio**

- Detecção (placa no lugar certo, IoU ≥ 0,50): precisão 0,604, recall 0,871, F1 0,713.
- Com a classe certa: precisão 0,541, recall 0,779, F1 0,639.
- Por dia de teste: F1 de 0,689 em 10/10 e 0,743 em 11/10.

**Onde mostrar:** Seção 9 (tabela modelo contra linha de base) e Seção 9.2 (mAP e tabela por classe).

**Se perguntarem**

- *"O que é mAP50 e mAP50-95?"* O mAP resume, para cada classe, quanto o modelo consegue de
  precisão em cada nível de recall, e tira a média entre as classes. O 50 conta como acerto a caixa
  que se sobrepõe pelo menos 50% à anotação; o 50-95 exige sobreposições de 50% a 95% e mede
  também se a caixa está justa.
- *"Por que a precisão é só 0,604?"* Porque ela é um piso. A base deixou muitas placas sem anotação,
  e o modelo é punido quando as encontra. Abrimos 54 das 150 detecções "sem placa anotada" do teste,
  sorteadas: 49 são placas reais, várias delas placas de velocidade máxima legíveis (Seção 9.3,
  figura 11). Na validação, foram 35 de 45 (Seção 8.3, figura 09).
- *"Por que o limiar é 0,41?"* Foi o de maior F1 na validação, exigindo a classe certa, e foi para
  o teste sem mudança. O F1 fica entre 0,69 e 0,73 para qualquer limiar de 0,20 a 0,60, então o
  resultado não depende de ajuste fino (Seção 8.2, figura 06).

## 2. Qual era o desempenho do baseline clássico? O ganho justifica o custo?

**Resposta curta.** O pipeline clássico da N1, por cor e forma, tem F1 de 0,108 no mesmo teste, com
o mesmo gabarito e o mesmo critério de acerto: encontra 31 das 263 placas e faz 282 detecções
erradas. O modelo chega a 0,713. O custo é tempo: na CPU, o modelo é 3,5 vezes mais lento, 513 ms
contra 148 ms por imagem; numa GPU, leva 28,5 ms, mais de 30 imagens por segundo. O ganho
justifica: o clássico perde 7 de cada 8 placas, e nenhuma economia de tempo compensa isso.

**Números de apoio**

| | Linha de base (N1) | Modelo |
|---|---|---|
| F1 de detecção, IoU ≥ 0,50 | 0,108 | 0,713 |
| F1 com IoU ≥ 0,30 (o critério da N1) | 0,125 | 0,713 |
| Placas encontradas | 31 de 263 | 229 de 263 |
| Tempo por imagem na CPU (mediana) | 148 ms | 513 ms |
| Tempo numa GPU T4 | não usa GPU | 28,5 ms |
| O que distribuir | código e parâmetros (poucos kB) | código e pesos (20 MB) |
| Treino | nenhum | cerca de 1 hora de GPU T4, gratuita no Colab |

O modelo ganha nos dois dias de teste: 0,689 contra 0,071 em 10/10 e 0,743 contra 0,160 em 11/10.

**Onde mostrar:** Seção 5 (linha de base), Seção 9 e 9.1 (comparação), Seção 9.5 (custo).

**Se perguntarem**

- *"A comparação é justa?"* É a mesma função de avaliação, o mesmo gabarito e o mesmo casamento por
  IoU da N1; só muda de onde vêm as caixas. Se ela favorece alguém, é a linha de base: os parâmetros
  da N1 foram calibrados com trechos que incluíam os dias de teste.
- *"E o tempo de 513 ms?"* Foi medido num notebook com outros programas abertos; sem essa
  concorrência, o modelo já tinha levado cerca de 350 ms. O número que vale é a proporção entre os
  dois, medidos lado a lado nas mesmas 100 imagens.
- *"O clássico não serve para nada, então?"* Serve de referência: é ele que mostra o tamanho do
  ganho. E ele roda sem GPU e sem treino, o que não muda o veredito, mas é o que ele tem a seu favor.

## 3. Em que condição o sistema falha?

**Resposta curta.** Ele falha em três situações que medimos e tem limites que não medimos. Medidas:
placa pequena e distante, abaixo de 25 px de lado, em que o acerto cai de 76% para 60%; placas
raras de desenho parecido, como os losangos amarelos de pista, que se confundem entre si; e a classe
`outra_placa`, que junta 41 tipos raros e tem o pior recall. Não medidas: noite, chuva, outra câmera
e outras regiões, porque a base é de uma única câmera, de dia, na serra gaúcha.

**Números de apoio**

- Placas perdidas na validação têm lado mediano de 27 px, contra 41 px das encontradas.
- As 8 `A-21e` (alargamento de pista) do teste saíram todas com a classe errada: 4 como `A-22`, 2
  como `A-42a`, 1 como `A-6` e 1 como `outra_placa`. Cada uma dessas classes tem de 10 a 14
  exemplos no treino.
- `outra_placa`: recall de 0,48 no teste (16 de 33).
- O modelo quase não troca uma placa por outra: na validação, de 254 placas, só 19 saíram com a
  classe errada, e 12 dessas envolvem `outra_placa`. O erro principal é não ver a placa pequena.

**Onde mostrar:** Seção 8.3 (matriz de confusão, figura 07, e erros sorteados, figura 08), Seção
9.3 (erros no teste, figura 10), Seção 11 (limitações).

**Se perguntarem**

- *"Por que essas classes se confundem?"* Têm a mesma forma e a mesma cor; o que as separa é um
  pictograma de poucos pixels no miolo. Forma e cor eram justamente o que o pipeline da N1 usava.
- *"Como resolveriam?"* Mais exemplos das classes raras, resolução de entrada maior ou inferência
  em recortes da imagem para as placas pequenas. Ficou fora por causa do congelamento.

## 4. Por que essa arquitetura, e não uma menor?

**Resposta curta.** Treinamos dois tamanhos do YOLO26 com a mesma configuração: o nano, com 2,5
milhões de parâmetros, e o small, com 10 milhões. Antes do treino, fixamos a regra: o small só
ficaria se ganhasse pelo menos 0,02 de mAP50 na validação. Ele ganhou 0,147, 0,770 contra 0,623. O
preço é 28,5 ms contra 9,5 ms por imagem numa T4, o que ainda passa de 30 imagens por segundo.

**Números de apoio**

| | Nano | Small |
|---|---|---|
| Parâmetros | 2,5 milhões | 10 milhões |
| mAP50 na validação | 0,623 | 0,770 |
| mAP50-95 na validação | 0,359 | 0,443 |
| Tempo por imagem na T4 | 9,5 ms | 28,5 ms |

**Onde mostrar:** Seção 7.1 (arquitetura e regra), Seção 8.1 (curvas, figura 05).

**Ressalva que vale dizer antes que perguntem.** Cada modelo treinou só 20 épocas, pelo prazo. Esse
orçamento curto pode ter favorecido o small, que aprende mais depressa: um treino de 100 épocas do
nano, interrompido, já estava em 0,708 na época 21. A regra foi aplicada como estava fixada.

**Se perguntarem**

- *"Por que YOLO26 e não YOLOv8?"* O enunciado não exige versão. O YOLO26 é a versão mais nova do
  Ultralytics, menor que o v8 no mesmo tamanho (o nano tem 2,6 milhões de parâmetros contra 3,2 do
  v8n) e ponta a ponta: a rede já entrega uma caixa por placa, sem a etapa de NMS depois.
- *"Por que 1.280 px e não os 640 do padrão?"* As imagens têm 1.248 px de largura. A placa mediana
  tem uns 42 px a 1.280; a 640, cairia para uns 21 px, e as 5% menores, para menos de 10 px.
- *"Por que transferência de aprendizado?"* Com pouco mais de mil imagens anotadas, treinar do zero
  não teria exemplos suficientes. O treino parte dos pesos do COCO e ajusta a rede inteira.
- *"Houve sobreajuste?"* Não no sentido de a validação piorar: em 20 épocas, nenhuma perda de
  validação volta a subir. Mas o vão entre treino e validação cresce, que é o começo da memorização
  (Seção 8.1).

## 5. Como vocês garantiram que não houve vazamento entre treino e teste?

**Resposta curta.** De duas formas. Primeiro, a divisão é por dia de captura: cada um dos 8 dias de
gravação vai inteiro para treino, validação ou teste, e o notebook verifica que nenhum dia, trecho ou
arquivo aparece em dois conjuntos. Descartamos a divisão do Roboflow porque ela punha no treino e no
teste fotos tiradas com até 3 segundos de diferença. Segundo, verificamos se a mesma placa física
aparece em dias diferentes, comparando a cena em volta de cada placa: achamos 5 placas repetidas, em
dois lugares, e o efeito nas métricas é desprezível.

**Números de apoio**

- Divisão adotada: treino com 5 dias (2.161 imagens), validação em 28/09 (399), teste em 10/10 e
  11/10 (403).
- Divisão do Roboflow, descartada: os 8 dias e 132 dos 190 trechos de gravação estavam misturados
  entre os conjuntos, com 28 pares de fotos quase iguais (até 3 s de diferença) em conjuntos
  diferentes (Seção 2.2, figura 01).
- Busca da mesma placa: 44 mil pares de cenas comparados por SIFT e RANSAC, com a própria placa
  mascarada; 40 pares revisados a olho; 3 são o mesmo lugar, somando 5 placas (4 das 263 do teste e
  1 das 254 da validação). Sem elas, o F1 com a classe certa no teste vai de 0,639 para 0,636
  (Seção 9.4, figura 12).

**Onde mostrar:** Seção 2 (divisão), Seção 2.2 (vazamento do Roboflow), Seção 9.4 (mesma placa).

**Se perguntarem**

- *"Então houve vazamento?"* Houve, pequeno e medido: um trevo de 11/10 que também foi gravado em
  09/10, e um marcador de perigo da validação. A busca não acha uma placa vista de ângulo muito
  diferente, e isso está escrito como limite.
- *"Por que não tiraram o trevo do teste?"* O efeito é de 0,003 no F1, e tirá-lo exigiria retreinar
  depois do congelamento.

---

## Limitações para apresentar sem esperar a pergunta

A orientação é clara: equipe que mostra os limites perde menos pontos que equipe que diz não ter
nenhum. São estes, em ordem de importância:

1. **Anotação esparsa.** Muitas placas reais da base não foram anotadas. A precisão medida é um piso,
   e o limiar foi escolhido contra um gabarito que pune acertos.
2. **Placas pequenas.** Abaixo de 25 px, o acerto cai de 76% para 60%.
3. **Classes raras e parecidas.** Losangos amarelos de pista se confundem; `outra_placa` junta 41
   tipos e tem recall de 0,48.
4. **Domínio único.** Uma câmera, de dia, na serra gaúcha. Noite, chuva e outra câmera não foram
   medidas.
5. **Treino curto.** 20 épocas por modelo; a comparação entre nano e small pode ter favorecido o small.
6. **Vazamento pequeno.** 5 placas repetidas entre treino e teste, sem efeito mensurável.

---

## Demonstração

O checklist pede uma demonstração gravada sobre imagens que o modelo nunca viu. Usamos fotos do
**teste**: nenhuma entrou no treino nem em escolha alguma, já que o limiar foi fixado na validação.
São 12 fotos sorteadas com semente fixa (42), 10 com placa anotada e 2 sem nenhuma, para mostrar
também o que o modelo faz onde não há placa. As 3 fotos do trevo de 11/10 que também estão no treino
(Seção 9.4) ficaram fora do sorteio.

### O que vai aparecer

| # | Foto | Anotada | O modelo encontra | O que dizer |
|---|---|---|---|---|
| 1 | 10/10, 17:39:04 | `outra_placa` | nada | Placa minúscula, muito distante: o limite de placa pequena |
| 2 | 10/10, 17:40:20 | `R-1` (PARE) | `R-1`, 0,59 | Acerto |
| 3 | 10/10, 17:45:49 | nenhuma | `S-14`, 0,79 | Placa azul real ao lado de um abrigo, sem anotação: a precisão é um piso |
| 4 | 10/10, 17:51:38 | `S-14` | nada | Placa azul pequena ao lado de um abrigo: perdida |
| 5 | 10/10, 18:08:08 | `A-2b` | `A-2b`, 0,83 | Acerto |
| 6 | 10/10, 18:12:33 | `S-14` | `S-14`, 0,80 | Acerto |
| 7 | 11/10, 16:20:41 | nenhuma | `R-19`, 0,66 | Placa de 60 km/h real, sem anotação: a precisão é um piso |
| 8 | 11/10, 16:23:59 | `I-4` | `I-4`, 0,80 | Acerto |
| 9 | 11/10, 16:27:48 | `R-19` | `R-19`, 0,80 | Acerto |
| 10 | 11/10, 16:29:05 | `I-4` | `I-4`, 0,92 | Acerto |
| 11 | 11/10, 16:32:52 | `A-2b` | `A-2b`, 0,66 | Acerto |
| 12 | 11/10, 16:43:27 | `I-4` | `I-4`, 0,91 | Acerto |

Resumo para falar: das 10 placas anotadas, 8 saem com a classe certa; as 2 perdidas são pequenas;
e as 2 "detecções a mais" são placas de verdade que a base não anotou.

### Como preparar

Precisa da base já baixada pelo notebook (Seção 1), que monta a pasta `n2_yolo` com as imagens de
teste: em `data/n2_yolo/` ou, se for usado `AED_PASTA_LOCAL`, ao lado da base baixada. No Windows
PowerShell, na raiz do repositório e com o ambiente ativado:

```powershell
$origem = "data\n2_yolo\teste\images"          # ajuste se a base estiver em outro lugar
New-Item -ItemType Directory -Force demonstracao\fotos | Out-Null
"2023-10-10_17-39-04", "2023-10-10_17-40-20", "2023-10-10_17-45-49", "2023-10-10_17-51-38",
"2023-10-10_18-08-08", "2023-10-10_18-12-33", "2023-10-11_16-20-41", "2023-10-11_16-23-59",
"2023-10-11_16-27-48", "2023-10-11_16-29-05", "2023-10-11_16-32-52", "2023-10-11_16-43-27" |
  ForEach-Object { Copy-Item "$origem\captura_$($_)_*.jpg" demonstracao\fotos }
```

A pasta `demonstracao/` fica só na máquina de quem grava: as imagens da base não são
redistribuídas no repositório.

### Roteiro da gravação, com a narração (cerca de 1 min 45 s)

É o bloco 6 do vídeo. A narração vai gravada na voz do Caio, enquanto a tela mostra cada passo. O texto abaixo tem o ritmo de fala de uns 130 palavras por
minuto; vale ler em voz alta uma vez antes de gravar. O comando que roda no terminal é:

```powershell
python inferir.py demonstracao\fotos --saida demonstracao\saida
```

| Tempo | Na tela | Fala |
|---|---|---|
| 0:00 a 0:15 | A pasta `demonstracao\fotos`, com as 12 fotos | "Esta é a demonstração do sistema em doze fotos dos dias de teste, dez e onze de outubro. O modelo nunca treinou nelas. Foram sorteadas com semente fixa, sem escolher a dedo: dez têm placa anotada, e duas não têm nenhuma." |
| 0:15 a 0:25 | O terminal: digitar e rodar o comando | "O pipeline de inferência roda com um comando, na CPU de um notebook comum, sem placa de vídeo." |
| 0:25 a 0:35 | A saída do terminal, foto a foto | "Para cada foto, o sistema mostra o código da placa, a descrição do CONTRAN, a confiança e a posição da placa na imagem." |
| 0:35 a 0:55 | As imagens anotadas que acertam: fotos 2, 5, 6 e 8 a 12 | "Das dez placas anotadas, oito saem com a classe certa: parada obrigatória, curvas à direita, velocidade máxima e placas de indicação na beira da estrada." |
| 0:55 a 1:10 | As fotos 1 e 4, sem caixa; se possível, com zoom na placa perdida | "As duas que ele perde são pequenas e distantes, como esta, que quase não se vê na foto. É o limite que o diagnóstico mostrou: abaixo de vinte e cinco pixels, o acerto cai." |
| 1:10 a 1:30 | As fotos 3 e 7, com a caixa do modelo | "E nestas duas fotos, que não têm nenhuma placa anotada, o modelo encontra uma placa de sessenta quilômetros por hora e uma placa azul ao lado de um abrigo de ônibus. São placas de verdade, que a base não anotou. Por isso a precisão que medimos é um piso." |
| 1:30 a 1:45 | Um dos arquivos JSON aberto | "Por fim, o mesmo resultado sai num arquivo JSON, pronto para outro sistema usar." |

A primeira foto leva uns 3 s no terminal, pela carga do modelo, e as outras uns 0,2 a 0,5 s cada:
o trecho do terminal pode ser acelerado na edição sem cortar nada.

Se a banca pedir vídeo, o `inferir.py` aceita: `python inferir.py video.mp4`, e grava o vídeo
anotado quadro a quadro.

---

## Perguntas que podem aparecer além das cinco

- *"Por que tiraram o `Del` (delineador)?"* Não é placa, e só foi anotado nos 4 primeiros dias: o
  modelo aprenderia o mesmo chevron como objeto em metade dos dias e como fundo na outra.
- *"Por que juntar 41 classes em `outra_placa`?"* Classes com menos de 10 exemplos no treino não
  ensinam nem podem ser medidas. Juntas, o modelo continua tendo de encontrá-las.
- *"Por que não espelhar as imagens no aumento de dados?"* Espelhar troca o sentido da placa: uma
  curva à direita vira uma curva à esquerda com o rótulo errado (Seção 6, figura 04).
- *"De onde saíram os valores do aumento de dados?"* De medições nas placas do treino: brilho e
  saturação até o percentil 5 medido, escala até o tamanho das placas mais distantes.
- *"O desbalanceamento atrapalhou?"* A maior classe do modelo (`R-19`, 222 exemplos) tem 22 vezes os
  exemplos da menor (`A-42a`, 10), e as classes com menos exemplos estão entre as que mais erram.
- *"Por que não reanotaram a base?"* Pelo prazo e pelo congelamento, que encerra a reanotação. Ficou
  documentado como limitação, com a medida de quanto ela pesa.
- *"A matriz de confusão é a do Ultralytics?"* Não. A que o Ultralytics gravou contradiz a própria
  tabela por classe do treino; a do notebook foi recalculada das predições (Seção 8.3).
