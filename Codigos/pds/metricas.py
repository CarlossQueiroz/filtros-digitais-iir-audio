"""Métricas de avaliação da filtragem (Fase 5; PLANEJAMENTO_FASE0.md, Seção 6).

Organizadas por nível de exigência sobre a referência:
  * nível 1 (sem referência): energia por faixa antes/depois, piso de ruído
    estacionário (percentil baixo da STFT), amplitude de componentes;
  * nível 2 (referência espectral): distância espectral logarítmica;
  * nível 3 (referência temporal, só na situação A): SNR, MSE e coeficiente
    de correlação, com atraso do filtro compensado.

Convenções: sinais em fundo de escala (FS); a referência é r[n] = g x1[n]
(Etapa 2: x2 = g x1 + v, atraso nulo).
"""

from __future__ import annotations

import numpy as np
from scipy import signal


# ------------------------------------------------------------------ nível 3
def mse(ref, est) -> float:
    """MSE = (1/N) sum (ref - est)^2."""
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    return float(np.mean((ref - est) ** 2))


def snr_referencia(ref, est) -> float:
    """SNR = 10 log10( sum ref^2 / sum (ref - est)^2 ), em dB."""
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    return float(10 * np.log10(np.sum(ref**2) / np.sum((ref - est) ** 2)))


def correlacao(ref, est) -> float:
    """Coeficiente de correlação de Pearson entre ref e est."""
    return float(np.corrcoef(np.asarray(ref, float), np.asarray(est, float))[0, 1])


def atraso_otimo(ref, est, atraso_max: int) -> int:
    """Atraso inteiro d em [0, atraso_max] que maximiza sum ref[n] est[n+d].

    Usado para compensar o atraso de um filtro causal antes das métricas de
    nível 3. Para filtros IIR (fase não linear) um atraso único só compensa
    parcialmente: é uma aproximação, registrada como limitação.
    """
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    n = len(ref)
    melhores = [float(np.dot(ref[: n - d], est[d:])) for d in range(atraso_max + 1)]
    return int(np.argmax(melhores))


def alinhar(ref, est, d: int):
    """Recorta ref[0:N-d] e est[d:N] (est atrasado de d amostras em relação a ref)."""
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    return (ref[: len(ref) - d], est[d:]) if d > 0 else (ref, est)


# ------------------------------------------------------------------ nível 1
def potencia_faixas(x, fs: float, faixas) -> list[float]:
    """Potência média em cada faixa [f_inf, f_sup) pela FFT do sinal inteiro (Parseval)."""
    x = np.asarray(x, float)
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    peso = np.full(len(f), 2.0)
    peso[0] = 1.0
    if n % 2 == 0:
        peso[-1] = 1.0
    e = peso * np.abs(X) ** 2 / n**2
    return [float(e[(f >= a) & (f < b)].sum()) for a, b in faixas]


def piso_ruido_stft(x, fs: float, nperseg: int = 4096, percentil: float = 10.0):
    """Piso de ruído estacionário: percentil baixo do espectro de potência da STFT
    em cada frequência (FS²/Hz). Devolve (f, piso)."""
    f, _, Z = signal.stft(np.asarray(x, float), fs, window="hann", nperseg=nperseg,
                          noverlap=3 * nperseg // 4, boundary=None, padded=False)
    w = signal.get_window("hann", nperseg)
    p = np.abs(Z) ** 2 * (np.sum(w) ** 2) / (fs * np.sum(w**2))  # escala de densidade
    p[1:-1] *= 2
    return f, np.percentile(p, percentil, axis=1)


# ------------------------------------------------------------------ nível 2
def distancia_espectral_log(dep_a, dep_b, mascara=None) -> float:
    """Distância espectral logarítmica RMS (dB) entre duas DEPs na mesma grade:
    sqrt( media( (10 log10 A - 10 log10 B)^2 ) ) nas frequências da máscara."""
    a, b = np.asarray(dep_a, float), np.asarray(dep_b, float)
    m = np.ones_like(a, bool) if mascara is None else np.asarray(mascara, bool)
    d = 10 * np.log10(a[m]) - 10 * np.log10(b[m])
    return float(np.sqrt(np.mean(d**2)))


# --------------------------------------------- critério de projeto (Fase 5)
def mse_previsto(dep_musica, dep_ruido, modulo_h, df: float) -> float:
    """MSE previsto no domínio da frequência para uma saída y = H{r + v}:
        integral [ S_r (1 - |H|)^2 + S_v |H|^2 ] df.
    Considera só o módulo (fase ideal): critério de projeto, não métrica final.
    O primeiro termo é a música perdida; o segundo, o ruído que permanece."""
    h = np.asarray(modulo_h, float)
    return float(np.sum(np.asarray(dep_musica) * (1 - h) ** 2 + np.asarray(dep_ruido) * h**2) * df)


def banda_ideal_otima(f, dep_musica, dep_ruido, f1_candidatas, f2_candidatas):
    """Banda [f1, f2] de um filtro IDEAL (|H| = 1 dentro, 0 fora) que minimiza
    o MSE previsto = (música fora da banda) + (ruído dentro da banda).

    Com somas acumuladas, cada par (f1, f2) custa O(1). Devolve
    (f1, f2, mse) do ótimo e a matriz de MSE (f1 x f2).
    """
    f = np.asarray(f, float)
    df = f[1] - f[0]
    # soma acumulada EXCLUSIVA: c[i] = soma dos bins 0..i-1, de modo que a
    # energia dos bins i1..i2-1 (banda [f1, f2)) é c[i2] - c[i1]
    cr = np.concatenate([[0.0], np.cumsum(dep_musica) * df])
    cv = np.concatenate([[0.0], np.cumsum(dep_ruido) * df])
    pr = cr[-1]
    i1 = np.searchsorted(f, f1_candidatas)
    i2 = np.searchsorted(f, f2_candidatas)
    m = pr - (cr[i2][None, :] - cr[i1][:, None]) + (cv[i2][None, :] - cv[i1][:, None])
    a, b = np.unravel_index(np.argmin(m), m.shape)
    return float(f[i1[a]]), float(f[i2[b]]), float(m[a, b]), m
