# Filtros Digitais IIR para Separação de Instrumentos e Redução de Ruído em Áudio

Projeto de Processamento Digital de Sinais que limpa uma gravação musical: separa uma **tuba** de um **flautim** e remove o **chiado** de fundo, sem estragar a música.

Os filtros foram projetados, convertidos para o computador e programados do zero em Python. Todas as especificações saíram de medições feitas nas próprias gravações.

📄 **Artigo completo:** [Artigo (unidade III) - Carlos e João.pdf](Artigo%20%28unidade%20III%29%20-%20Carlos%20e%20Jo%C3%A3o.pdf)

---

## O problema, em linguagem simples

Recebemos duas gravações da mesma música, tocada por uma tuba e um flautim:

- **Sinal 1:** a gravação limpa;
- **Sinal 2:** a mesma gravação, coberta por um chiado constante, parecido com o de um rádio fora de sintonia.

O trabalho tinha dois objetivos:

1. **Separar os instrumentos**, ou seja, gerar um áudio só com a tuba e outro só com o flautim;
2. **Limpar o Sinal 2**, tirando o máximo de chiado sem levar a música junto.

### Por que isso é possível?

Todo som é feito de vibrações, e a **frequência**, medida em hertz (Hz), diz quão rápida é a vibração:

- **sons graves**, como a tuba, vibram devagar e têm frequência baixa;
- **sons agudos**, como o flautim, vibram rápido e têm frequência alta.

Um **filtro digital** funciona como uma peneira de frequências: deixa passar uma faixa e barra outra. Ao medir as gravações, descobrimos que a tuba ocupa de 73 a 882 Hz e o flautim de 1170 a 8752 Hz. Entre os dois existe uma "faixa vazia", e foi exatamente ali que posicionamos o corte, entre 884 e 1146 Hz.

O chiado é diferente: ele se espalha por todas as frequências, inclusive as da música. Por isso, removê-lo exige um equilíbrio entre tirar ruído e preservar música.

---

## Resultados

| O que foi medido | Resultado |
|---|---|
| Redução do ruído | **11 dB** (a potência do ruído caiu para menos de um décimo) |
| Redução acima de 2,8 kHz, onde o ruído domina | **26 dB** |
| Alteração na faixa da música | apenas **−0,03 dB** (praticamente nula) |
| Relação sinal-ruído entre as componentes filtradas | de **11,4 dB** para **22,4 dB** |
| Componentes musicais preservados | **31 de 49**, incluindo toda a tuba e as notas fundamentais do flautim |
| Separação dos instrumentos | o instrumento rejeitado fica pelo menos 55,8 dB abaixo do preservado (um fator de mais de 380 mil em potência) |

> **Sobre o decibel (dB):** é uma escala que compara intensidades. Cada 10 dB a menos significam dez vezes menos potência. Por isso, 11 dB de redução deixam o ruído com menos de um décimo da potência original.

### Ouça você mesmo

Os áudios gerados pelos filtros estão na pasta [`Audios/`](Audios/), em WAV de 16 bits a 48 kHz:

| Arquivo | O que é |
|---|---|
| [`Sinal - filtrado com redução de ruido.wav`](Audios/Sinal%20-%20filtrado%20com%20redu%C3%A7%C3%A3o%20de%20ruido.wav) | O Sinal 2 com o chiado reduzido |
| [`Sinal - tuba.wav`](Audios/Sinal%20-%20tuba.wav) | Só a tuba, separada do Sinal 1 |
| [`Sinal - flautim.wav`](Audios/Sinal%20-%20flautim.wav) | Só o flautim, separado do Sinal 1 |

🎬 **Comparação em vídeo:** [`antes_depois.mp4`](Video/antes_depois.mp4) toca 8 s da gravação com ruído e o mesmo trecho filtrado, seguidos da tuba e do flautim separados. O espectrograma acompanha o som.

---

## Como o projeto funciona, passo a passo

1. **Medir antes de projetar.** Analisamos as gravações no domínio da frequência, com a transformada de Fourier (FFT) e o método de Welch, para descobrir onde estão a tuba, o flautim e o ruído. Também confirmamos que o ruído do Sinal 2 é *branco* (espalhado igualmente por todas as frequências) e foi somado à gravação limpa.
2. **Projetar os filtros "no papel".** A partir das medidas, projetamos filtros analógicos do tipo **Chebyshev II**. Entre as opções que não distorcem a música, esse tipo é o que atinge a especificação com o filtro mais simples.
3. **Levar o filtro para o computador.** Convertemos os filtros analógicos em digitais pela **transformação bilinear com pré-distorção**, que preserva as frequências de corte com precisão.
4. **Programar os filtros do zero.** Cada filtro vira uma *equação de diferenças*, uma conta feita amostra por amostra. Implementamos três estruturas diferentes e mostramos que a escrita em uma única equação é numericamente frágil. A solução foi dividir o filtro em uma **cascata de pequenos filtros de 2ª ordem**, cujo erro numérico ficou bilhões de vezes menor.
5. **Escolher o filtro de ruído com um critério objetivo.** Como o ruído ocupa todas as frequências, cortar ruído também corta música. O melhor filtro foi escolhido pelo menor erro em relação à gravação limpa, equilibrando a música removida e o ruído restante. O resultado foi um passa-baixas em 1774 Hz, logo acima da nota mais aguda do flautim.

A biblioteca SciPy foi usada **apenas para conferir** os resultados. Toda a filtragem é feita pela implementação própria.

---

## Para quem é da área

| Item | Detalhe |
|---|---|
| Sinais | WAV PCM de 16 bits, mono, 48 kHz, 936 048 amostras (19,5 s) |
| Análise espectral | FFT com janela de Hann; DEP de Welch (L = 32 768, Δf = 1,465 Hz, 50 % de sobreposição) |
| Modelo do ruído | x₂[n] = g·x₁[n] + v[n], com atraso nulo e g = 0,92114; v branco e gaussiano; SNR de entrada de 11,42 dB |
| Separação | PB Chebyshev II de ordem 11 e PA de ordem 12; bordas em 884,03 e 1146,24 Hz; A_p = 1 dB; A_s = 55,84 dB (PB) e 60,00 dB (PA) |
| Discretização | bilinear com pré-distorção (K = 2f_s); coeficientes das seções deduzidos simbolicamente (SymPy) |
| Estruturas | FD-I e FD-II globais e cascata de SOS em FD-II, todas implementadas amostra a amostra |
| Precisão numérica | forma global: até 6 polos instáveis com coeficientes de 7 algarismos; cascata: erro ≤ −286 dBFS em relação a uma referência de 40 algarismos (mpmath) |
| Filtro de ruído | critério de MSE mínimo previsto em relação à referência; PB Chebyshev II de ordem 9, f_p = 1799,6 Hz, f_st = 1977,0 Hz |
| Avaliação | potência do ruído de −26,73 para −37,77 dBFS; SNR entre componentes de 11,42 para 22,43 dB; SNR no tempo de 13,46 dB, com a diferença atribuída à fase não linear do IIR |

A discussão completa, com equações, figuras, tabelas e referências, está no artigo.

---

## Estrutura do repositório

```
├── Artigo (unidade III) - Carlos e João.pdf   Artigo final
├── Audios/                 Áudios gerados pelos filtros
├── Video/                  Vídeo comparando o áudio antes e depois do filtro
├── Codigos/
│   ├── pds/                Biblioteca própria: análise espectral, projeto analógico,
│   │                       discretização, estruturas de filtros, métricas, gráficos
│   ├── etapas/             Um script por etapa do projeto (e0 a e7)
│   └── testes/             Testes automatizados da biblioteca (pytest)
└── requirements.txt        Bibliotecas Python utilizadas
```

### O que cada etapa faz

| Script | Etapa |
|---|---|
| `e0_registrar_integridade.py` | Registra a impressão digital (SHA-256) dos áudios originais, que nunca são alterados |
| `e1_importacao.py` | Lê e caracteriza os arquivos de áudio |
| `e2_analise_espectral.py` | Mede o espectro e localiza os componentes de cada instrumento |
| `e2_correspondencia_ruido.py` | Compara os dois sinais e caracteriza o ruído |
| `e3_filtros_analogicos.py` | Projeta os filtros analógicos de separação |
| `e4a_discretizacao.py` | Converte os filtros para o domínio digital (bilinear) |
| `e4b_equacoes_diferencas.py` | Monta e valida as equações de diferenças |
| `e4c_estruturas.py` | Implementa e compara as estruturas (formas diretas e cascata) |
| `e4d_comparacao.py` | Compara as respostas analógica e digital |
| `e5_filtro_ruido.py` | Escolhe, projeta e aplica o filtro de redução de ruído |
| `e6_exportacao.py` | Exporta os áudios filtrados |
| `e7_consolidacao.py` | Organiza figuras e tabelas na numeração do artigo |

---

## Como executar

**Pré-requisitos:** Python 3.13 (versões próximas devem funcionar).

**1. Instale as dependências:**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

**2. Adicione os áudios originais.** As gravações originais foram fornecidas na disciplina e **não estão incluídas** neste repositório. Crie a pasta `audio/originais/` na raiz do repositório e coloque nela `Sinal1.wav` e `Sinal2.wav`.

**3. Rode as etapas em ordem**, a partir da raiz do repositório:

```bash
python Codigos/etapas/e0_registrar_integridade.py
python Codigos/etapas/e1_importacao.py
python Codigos/etapas/e2_analise_espectral.py
python Codigos/etapas/e2_correspondencia_ruido.py
python Codigos/etapas/e3_filtros_analogicos.py
python Codigos/etapas/e4a_discretizacao.py
python Codigos/etapas/e4b_equacoes_diferencas.py
python Codigos/etapas/e4c_estruturas.py
python Codigos/etapas/e4d_comparacao.py
python Codigos/etapas/e5_filtro_ruido.py
python Codigos/etapas/e6_exportacao.py
```

Cada etapa lê o que a anterior gravou. Ao final, as pastas `dados/` (parâmetros e tabelas), `figuras/` e `audio/filtrados/` terão sido criadas com todos os resultados. Os áudios gerados são idênticos, bit a bit, aos da pasta `Audios/`.

A etapa `e7_consolidacao.py` só organiza figuras e tabelas na numeração usada no artigo. Ela depende de arquivos de documentação do artigo que não fazem parte deste repositório.

**4. Rode os testes (opcional):**

```bash
# Windows (PowerShell): $env:PYTHONPATH = "Codigos"    |    Linux/macOS: export PYTHONPATH=Codigos
python -m pytest Codigos/testes
```

### Nota sobre os comentários do código

Os comentários citam "Fase N" para as etapas do projeto e "PROMPT x.y" para os itens do enunciado da disciplina. As referências a documentos de planejamento apontam para material interno do trabalho, que não faz parte deste repositório.

---

## Glossário

| Termo | Significado |
|---|---|
| **Frequência (Hz)** | Quantas vezes por segundo um som vibra. Grave = poucas vezes; agudo = muitas vezes |
| **Espectro** | "Raio-X" de um som: mostra a intensidade em cada frequência |
| **Ruído branco** | Chiado com energia igual em todas as frequências |
| **Decibel (dB)** | Escala para comparar intensidades; −10 dB = dez vezes menos potência |
| **SNR (relação sinal-ruído)** | Quanto a música está acima do ruído; quanto maior, mais limpo |
| **Filtro passa-baixas / passa-altas** | Deixa passar só os graves / só os agudos |
| **Filtro IIR** | Filtro digital que reaproveita as próprias saídas anteriores no cálculo, o que o torna eficiente |
| **Chebyshev II** | Uma "receita" clássica de filtro: corte bem definido e sem distorcer a faixa preservada |
| **Transformação bilinear** | Método para converter um filtro analógico em digital |
| **Cascata de seções de 2ª ordem** | Divisão de um filtro grande em vários filtros pequenos em sequência, o que o torna mais preciso |

---

## Autores

**Carlos Henrique de Queiroz** e **João Lucas Oliveira de Andrade**
Curso de Engenharia de Computação — Universidade Federal Rural do Semi-Árido (UFERSA), Campus Pau dos Ferros
