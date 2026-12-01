"""Análise espectral (Fase 2; PROMPT 2.2 e base para 2.3).

Ferramentas, todas baseadas na FFT [Cooley e Tukey, 1965]:

  * espectro de amplitude global (FFT do sinal inteiro, janela de Hann),
    com correção do ganho coerente da janela [Harris, 1978];
  * densidade espectral de potência (DEP) e espectro de potência por Welch
    [Welch, 1967], com intervalo de confiança qui-quadrado;
  * espectrograma (STFT), para a evolução temporal do conteúdo;
  * detecção de picos, nota musical mais próxima e relações harmônicas;
  * energia acumulada em frequência.

Convenções de unidade: sinais em fundo de escala (FS); frequências em Hz;
DEP em FS²/Hz (em dB: dB re 1 FS²/Hz); amplitudes em FS (em dB: dBFS).
"""

from __future__ import annotations

import numpy as np
from scipy import signal, stats

NOMES_NOTAS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def remover_dc(x: np.ndarray) -> np.ndarray:
    """Subtrai a média (nível DC), que de outro modo apareceria em f = 0."""
    return x - np.mean(x)


# ---------------------------------------------------------------------------
# Espectro de amplitude global (FFT)
# ---------------------------------------------------------------------------
def espectro_amplitude_fft(x: np.ndarray, fs: float, janela: str = "hann"):
    """Espectro de amplitude unilateral do sinal inteiro.

    X[k] = soma_n w[n] x[n] e^{-j 2 pi k n / N},   f_k = k fs / N
    Para uma senoide de amplitude A centrada em um bin, |X[k]| = A * S1 / 2,
    em que S1 = soma_n w[n] é o ganho coerente (não normalizado) da janela.
    Assim, a amplitude estimada é:
        A[k] = 2 |X[k]| / S1      (k fora de DC e de Nyquist)
        A[0] = |X[0]| / S1        (DC e Nyquist não são duplicados)
    Resolução (espaçamento entre bins): df = fs / N.
    """
    n = x.size
    w = signal.get_window(janela, n, fftbins=True)
    X = np.fft.rfft(w * x)
    a = np.abs(X) / np.sum(w)
    a[1:] *= 2.0
    if n % 2 == 0:
        a[-1] /= 2.0  # bin de Nyquist não é duplicado
    f = np.fft.rfftfreq(n, d=1.0 / fs)
    return f, a


# ---------------------------------------------------------------------------
# Welch: DEP, espectro de potência e incerteza
# ---------------------------------------------------------------------------
def dep_welch(x: np.ndarray, fs: float, nperseg: int, sobreposicao: float = 0.5,
              janela: str = "hann"):
    """DEP unilateral por Welch (FS²/Hz). Integral da DEP = potência média."""
    noverlap = int(round(sobreposicao * nperseg))
    return signal.welch(x, fs, window=janela, nperseg=nperseg, noverlap=noverlap,
                        scaling="density", detrend="constant")


def amplitude_welch(x: np.ndarray, fs: float, nperseg: int, sobreposicao: float = 0.5,
                    janela: str = "hann"):
    """Amplitude média no tempo de componentes senoidais, via Welch.

    Com scaling='spectrum', S[k] = 2|X_w[k]|^2 / S1^2 (unilateral); para uma
    senoide de amplitude A centrada em um bin, S = A^2/2, logo A = sqrt(2 S).
    Para música (não estacionária), o valor é a amplitude equivalente da
    componente MÉDIA ao longo de todos os segmentos.
    """
    noverlap = int(round(sobreposicao * nperseg))
    f, s = signal.welch(x, fs, window=janela, nperseg=nperseg, noverlap=noverlap,
                        scaling="spectrum", detrend="constant")
    return f, np.sqrt(2.0 * s)


def numero_segmentos_welch(n: int, nperseg: int, sobreposicao: float = 0.5) -> int:
    """K = 1 + floor((N - L) / D), com passo D = L - sobreposição."""
    passo = nperseg - int(round(sobreposicao * nperseg))
    return 1 + (n - nperseg) // passo


def graus_liberdade_welch(n: int, nperseg: int, sobreposicao: float = 0.5,
                          janela: str = "hann") -> float:
    """Graus de liberdade equivalentes (nu) da estimativa de Welch.

    Para K segmentos com passo D e janela w, a correlação entre segmentos
    vizinhos reduz a independência das médias [Welch, 1967]:
        nu = 2K / (1 + 2 * soma_{m=1}^{K-1} (1 - m/K) rho(m)^2)
        rho(m) = soma_n w[n] w[n + mD] / soma_n w[n]^2
    Sem sobreposição, rho(m) = 0 e nu = 2K.
    """
    k = numero_segmentos_welch(n, nperseg, sobreposicao)
    passo = nperseg - int(round(sobreposicao * nperseg))
    w = signal.get_window(janela, nperseg, fftbins=True)
    energia = np.sum(w**2)
    soma = 0.0
    for m in range(1, k):
        desloc = m * passo
        if desloc >= nperseg:
            break
        rho = np.sum(w[: nperseg - desloc] * w[desloc:]) / energia
        soma += (1.0 - m / k) * rho**2
    return 2.0 * k / (1.0 + 2.0 * soma)


def intervalo_confianca_dep(nu: float, confianca: float = 0.95) -> tuple[float, float]:
    """Fatores multiplicativos (inferior, superior) do IC da DEP verdadeira.

    nu * P_est / P ~ qui-quadrado(nu)  =>
    P in [nu P_est / chi2_{1-a/2}, nu P_est / chi2_{a/2}]
    Em dB, somam-se 10 log10 dos fatores ao valor estimado.
    """
    a = 1.0 - confianca
    return nu / stats.chi2.ppf(1 - a / 2, nu), nu / stats.chi2.ppf(a / 2, nu)


# ---------------------------------------------------------------------------
# Espectrograma
# ---------------------------------------------------------------------------
def espectrograma(x: np.ndarray, fs: float, nperseg: int, sobreposicao: float = 0.75,
                  janela: str = "hann"):
    """STFT em DEP (FS²/Hz): devolve (f, t, S), S com forma (freq, tempo)."""
    noverlap = int(round(sobreposicao * nperseg))
    return signal.spectrogram(x, fs, window=janela, nperseg=nperseg, noverlap=noverlap,
                              scaling="density", mode="psd", detrend="constant")


# ---------------------------------------------------------------------------
# Picos, notas e harmônicos
# ---------------------------------------------------------------------------
def detectar_picos(f: np.ndarray, valor_db: np.ndarray, proeminencia_db: float,
                   faixa_dinamica_db: float, fmin: float = 0.0) -> np.ndarray:
    """Índices dos picos com proeminência >= proeminencia_db e nível dentro
    de faixa_dinamica_db abaixo do maior valor (acima de fmin)."""
    idx, _ = signal.find_peaks(valor_db, prominence=proeminencia_db)
    idx = idx[(valor_db[idx] >= valor_db.max() - faixa_dinamica_db) & (f[idx] >= fmin)]
    return idx


def proeminencias(valor_db: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Proeminência (dB) de cada pico em idx."""
    return signal.peak_prominences(valor_db, idx)[0]


def nota_mais_proxima(freq_hz: float, la4_hz: float = 440.0) -> dict:
    """Nota do temperamento igual mais próxima (notação científica, A4 = 440 Hz).

    f(m) = la4 * 2^((m - 69)/12), m = número MIDI (A4 = 69, C4 = 60)
    desvio em cents = 1200 log2(f / f_nota)
    """
    m = int(round(69 + 12 * np.log2(freq_hz / la4_hz)))
    f_nota = la4_hz * 2.0 ** ((m - 69) / 12)
    return {
        "nota": f"{NOMES_NOTAS[m % 12]}{m // 12 - 1}",
        "midi": m,
        "f_nota_hz": f_nota,
        "desvio_cents": 1200.0 * np.log2(freq_hz / f_nota),
    }


def frequencia_nota(nome: str, la4_hz: float = 440.0) -> float:
    """Frequência (Hz) de uma nota em notação científica, ex.: 'D1', 'C#4', 'Bb7'."""
    nome = nome.strip()
    letra, resto = nome[0].upper(), nome[1:]
    alteracao = 0
    if resto[:1] in ("#", "b"):
        alteracao = 1 if resto[0] == "#" else -1
        resto = resto[1:]
    oitava = int(resto)
    m = 12 * (oitava + 1) + NOMES_NOTAS.index(letra) + alteracao
    return la4_hz * 2.0 ** ((m - 69) / 12)


def relacoes_harmonicas(freqs: np.ndarray, tolerancia_rel: float, n_max: int) -> list[list[tuple[int, float]]]:
    """Para cada frequência, as frequências MENORES da lista das quais ela
    pode ser o n-ésimo harmônico (2 <= n <= n_max):
        |f_i / (n f_j) - 1| <= tolerancia_rel
    Devolve, para cada i, a lista de pares (n, f_j).
    """
    freqs = np.asarray(freqs, dtype=float)
    saida = []
    for fi in freqs:
        rel = []
        for fj in freqs[freqs < fi]:
            n = int(round(fi / fj))
            if 2 <= n <= n_max and abs(fi / (n * fj) - 1.0) <= tolerancia_rel:
                rel.append((n, float(fj)))
        saida.append(rel)
    return saida


# ---------------------------------------------------------------------------
# Energia por faixa
# ---------------------------------------------------------------------------
def energia_faixa(f: np.ndarray, dep: np.ndarray, f_inf: float, f_sup: float) -> float:
    """Potência média na faixa [f_inf, f_sup): soma de DEP * df (FS²)."""
    df = f[1] - f[0]
    m = (f >= f_inf) & (f < f_sup)
    return float(np.sum(dep[m]) * df)


def frequencias_energia_acumulada(f: np.ndarray, dep: np.ndarray, fracoes) -> dict:
    """Menor frequência abaixo da qual está a fração p da potência total."""
    acum = np.cumsum(dep)
    acum = acum / acum[-1]
    return {float(p): float(f[np.searchsorted(acum, p)]) for p in fracoes}


def faixas_oitava(f_min: float, f_max: float, f_ref: float = 1000.0) -> list[tuple[float, float, float]]:
    """Faixas de oitava de base 2 centradas em f_ref * 2^k: (f_inf, f_c, f_sup),
    com f_inf = f_c / sqrt(2) e f_sup = f_c * sqrt(2), cobrindo [f_min, f_max]."""
    faixas = []
    k = int(np.floor(np.log2(f_min / f_ref)))
    while True:
        fc = f_ref * 2.0**k
        fi, fsup = fc / np.sqrt(2), fc * np.sqrt(2)
        if fi >= f_max:
            break
        if fsup > f_min:
            faixas.append((fi, fc, min(fsup, f_max)))
        k += 1
    return faixas
