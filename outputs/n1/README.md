# Saídas da N1

Tudo aqui é gravado pelo notebook [`checkpoint1_pipeline_pdi.ipynb`](../../notebooks/checkpoint1_pipeline_pdi.ipynb),
o pipeline clássico que virou a linha de base do projeto. O notebook da N2 lê dois destes arquivos:
`parametros_adotados.json`, para rodar a linha de base com os parâmetros congelados, e
`avaliacao_por_imagem.csv`, para conferir que reproduz a N1 imagem por imagem.

## Tabelas

| Arquivo | Seção | Conteúdo |
|---|---|---|
| `inventario_dataset.csv` | 2 | Uma linha por imagem da base: conjunto do Roboflow, dimensões, objetos e classes anotadas |
| `parametros_adotados.json` | 10 | Registro completo da execução: todos os parâmetros adotados, de onde veio cada um, versões e semente |
| `parametros_adotados.md` | 10 | Os mesmos parâmetros numa tabela legível |
| `busca_em_grade.csv` | 10 | Todas as configurações testadas na busca em grade, com precisão, recall e F1 de cada uma |
| `comparacao_limiarizacao.csv` | 10 | Os quatro métodos de limiarização (global, Otsu, Otsu restrito e adaptativa) medidos na mesma amostra |
| `ablacao_preprocessamento.csv` | 10 | O efeito de ligar e desligar o CLAHE e a suavização |
| `avaliacao_por_imagem.csv` | 10 | Na validação retida: placas detectadas, anotadas, acertos, erros e limiar de Otsu, imagem a imagem |
| `limiares_por_imagem.csv` | 7 | O limiar de Otsu de cada imagem, diagnóstico da variação de iluminação |
| `descritores_objetos.csv` | 7 | Uma linha por objeto detectado: forma, área, perímetro, centroide, caixa, circularidade, solidez, extensão e momentos de Hu |
| `distribuicao_formas.csv` | 10 | Quantos objetos de cada forma geométrica, e quantos ambíguos |

## Figuras (`figuras/`)

| Figura | Seção | O que mostra |
|---|---|---|
| `00_escala_do_objeto.png` | 2.1 | O tamanho das placas anotadas, de onde saem os kernels da morfologia |
| `00d_histogramas_canais.jpg` | 3.2.1 | Histogramas dos canais de cor, base da escolha do espaço de cor |
| `00b_calibracao_cromatica.png` | 5.0 | A matiz das placas anotadas, de onde saem as faixas de cor |
| `00c_recortes_por_faixa.jpg` | 5.0 | Recortes de placas em cada faixa de cor |
| `01_escolha_de_parametros.png` | 5.2 | Portas de saturação, limites de área e método de limiarização escolhidos por F1 |
| `02_ablacao_preprocessamento.png` | 6 | O efeito de cada etapa de pré-processamento |
| `03_histograma_limiares.png` | 6.1 | A distribuição do limiar de Otsu entre as imagens |
| `04_pipeline_01_…` a `04_pipeline_06_…` | 7 | Seis imagens de validação sorteadas, antes e depois de cada etapa do pipeline |
| `05_mosaico_deteccoes.jpg` | 7 | Detecções do pipeline em várias imagens |
| `06_rois_normalizadas.jpg` | 7 | As regiões detectadas, recortadas e normalizadas |
| `07_avaliacao_quantitativa.png` | 8 | Precisão, recall e F1 na validação retida |
