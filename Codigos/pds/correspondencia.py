"""Verificação da correspondência entre os sinais 1 e 2 (critérios C1–C6)
e caracterização estatística do ruído (Fase 2).

Modelo testado (hipótese, não premissa):
    x2[n] = g * x1[n - d] + v[n]
com ganho g, atraso d (amostras) e v não correlacionado com x1.
Se o modelo for confirmado, o resíduo r[n] = x2[n] - g x1[n - d] é uma
estimativa de v[n] (o ruído na escala do Sinal 2).

Referência dos critérios: documentacao/PLANEJAMENTO_FASE0.md, Seção 5.3.
"""

from __future__ import annotations

import numpy as np
from scipy import signal, stats


# ---------------------------------------------------------------------------
# Correlação cruzada e atraso (C4)
# ---------------------------------------------------------------------------
def correlacao_normalizada(x2: np.ndarray, x1: np.ndarray):
    """Correlação cruzada normalizada c(l) / sqrt(E1 E2), via FFT.

    c(l) = soma_n x2[n] x1[n - l]; |rho(l)| <= 1 (desigualdade de Cauchy-Schwarz).
    Devolve (lags, rho). Atraso positivo: x2 atrasado em relação a x1.
    """
    c = signal.correlate(x2, x1, mode="full", method="fft")
    lags = signal.correlation_lags(x2.size, x1.size, mode="full")
    return lags, c / np.sqrt(np.sum(x1**2) * np.sum(x2**2))


def pico_correlacao(lags: np.ndarray, rho: np.ndarray, exclusao: int) -> dict:
    """Atraso do pico de |rho| e razão entre o maior valor fora de
    +/- exclusao amostras do pico (lóbulo secundário) e o pico."""
    k = int(np.argmax(np.abs(rho)))
    fora = np.abs(rho).copy()
    fora[max(0, k - exclusao): k + exclusao + 1] = 0.0
    j = int(np.argmax(fora))
    return {
        "atraso_amostras": int(lags[k]),
        "rho_pico": float(rho[k]),
        "rho_secundario": float(rho[j]),
        "atraso_secundario_amostras": int(lags[j]),
        "razao_secundario_pico": float(abs(rho[j]) / abs(rho[k])),
    }


def alinhar(x2: np.ndarray, x1: np.ndarray, atraso: int):
    """Trechos sobrepostos de x1 e x2 após compensar o atraso."""
    if atraso >= 0:
        return x1[: x1.size - atraso], x2[atraso:]
    return x1[-atraso:], x2[: x2.size + atraso]


def segmentos(n: int, comprimento: int):
    """Inícios de segmentos consecutivos, sem sobreposição, que cabem em n."""
    return range(0, n - comprimento + 1, comprimento)


def analise_por_segmento(x2: np.ndarray, x1: np.ndarray, comprimento: int,
                         exclusao: int) -> list[dict]:
    """Atraso, correlação e ganho de mínimos quadrados por segmento."""
    saida = []
    for ini in segmentos(min(x1.size, x2.size), comprimento):
        a, b = x1[ini: ini + comprimento], x2[ini: ini + comprimento]
        lags, rho = correlacao_normalizada(b, a)
        p = pico_correlacao(lags, rho, exclusao)
        saida.append({"inicio_amostra": ini, **p, "ganho_mq": ganho_minimos_quadrados(b, a)})
    return saida


# ---------------------------------------------------------------------------
# Ganho e resíduo (C3, C5)
# ---------------------------------------------------------------------------
def ganho_minimos_quadrados(x2: np.ndarray, x1: np.ndarray) -> float:
    """g que minimiza soma (x2 - g x1)^2:  g = <x1, x2> / <x1, x1>.

    Se v não é correlacionado com x1, E[<x1, v>] = 0 e a estimativa é não
    tendenciosa, mesmo com ruído de banda larga presente.
    """
    return float(np.dot(x1, x2) / np.dot(x1, x1))


def residuo(x2: np.ndarray, x1: np.ndarray, ganho: float) -> np.ndarray:
    """r[n] = x2[n] - g x1[n] (sinais já alinhados)."""
    return x2 - ganho * x1


def coerencia_media(a: np.ndarray, b: np.ndarray, fs: float, nperseg: int,
                    f_inf: float, f_sup: float, sobreposicao: float = 0.5) -> dict:
    """Coerência quadrática de magnitude C(f) = |S_ab|^2 / (S_aa S_bb), média
    e máximo na faixa [f_inf, f_sup].

    Para sinais independentes, a estimativa com K segmentos tem viés ~ 1/K;
    esse valor é a referência de "coerência nula" usada no critério C5.
    """
    noverlap = int(round(sobreposicao * nperseg))
    f, c = signal.coherence(a, b, fs, nperseg=nperseg, noverlap=noverlap)
    m = (f >= f_inf) & (f <= f_sup)
    passo = nperseg - noverlap
    k = 1 + (min(a.size, b.size) - nperseg) // passo
    return {"media": float(c[m].mean()), "maximo": float(c[m].max()),
            "segmentos": int(k), "referencia_independentes_1_sobre_K": 1.0 / k}


# ---------------------------------------------------------------------------
# Estatística do ruído
# ---------------------------------------------------------------------------
def planura_espectral(dep: np.ndarray) -> float:
    """Planura espectral = média geométrica / média aritmética da DEP.

    Vale 1 para DEP constante (ruído branco ideal) e tende a 0 para
    espectros concentrados em poucas frequências (tonais).
    """
    dep = dep[dep > 0]
    return float(np.exp(np.mean(np.log(dep))) / np.mean(dep))


def estatisticas_ruido(r: np.ndarray, fs: float, comprimento_seg: int) -> dict:
    """Momentos e estacionariedade do nível (RMS por segmento)."""
    rms_seg = np.array([np.sqrt(np.mean(r[i: i + comprimento_seg] ** 2))
                        for i in segmentos(r.size, comprimento_seg)])
    return {
        "media": float(np.mean(r)),
        "desvio_padrao": float(np.std(r)),
        "rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(r**2)))),
        "assimetria": float(stats.skew(r)),
        "curtose_excesso": float(stats.kurtosis(r)),  # 0 para distribuição gaussiana
        "rms_segmentos_dbfs_min": float(20 * np.log10(rms_seg.min())),
        "rms_segmentos_dbfs_max": float(20 * np.log10(rms_seg.max())),
        "segmentos": int(rms_seg.size),
        "duracao_segmento_s": comprimento_seg / fs,
    }
