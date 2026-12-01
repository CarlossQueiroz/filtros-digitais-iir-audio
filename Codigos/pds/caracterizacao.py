"""Estatísticas de caracterização no domínio do tempo (Fase 1, etapa 2.1).

Todas as grandezas são calculadas sobre o sinal normalizado em fundo de
escala (|x| <= 1; ver io_audio.para_ponto_flutuante). Convenções:

  * nível DC          : média  mu = (1/N) * soma x[n]
  * RMS               : sqrt( (1/N) * soma x[n]^2 )          (inclui o DC)
  * RMS da parte AC   : sqrt( (1/N) * soma (x[n] - mu)^2 )   (desvio-padrão)
  * pico              : max |x[n]|
  * dBFS              : 20*log10(valor), com fundo de escala = 1,0.
                        Por esta convenção, uma senoide de amplitude 1,0
                        tem RMS de -3,01 dBFS.
  * fator de crista   : pico / RMS  (em dB: 20*log10(pico/RMS)).
                        Senoide: sqrt(2) = 3,01 dB.

Nenhum limiar arbitrário é usado aqui: a detecção de "silêncio" baseada em
limiar depende da análise da Fase 2. Nesta fase, contam-se apenas amostras
exatamente nulas e amostras nos extremos da representação inteira.
"""

from __future__ import annotations

import numpy as np


def db20(valor: float) -> float:
    """20*log10(valor); devolve -inf para valor nulo."""
    return float(20.0 * np.log10(valor)) if valor > 0 else float("-inf")


def comprimento_sequencia_nula(x: np.ndarray, do_inicio: bool = True) -> int:
    """Quantidade de amostras exatamente iguais a zero no início (ou no fim)."""
    v = x if do_inicio else x[::-1]
    nao_nulos = np.flatnonzero(v != 0)
    return int(len(v) if nao_nulos.size == 0 else nao_nulos[0])


def estatisticas_tempo(x_norm: np.ndarray, fs: int) -> dict:
    """Estatísticas gerais de um sinal mono normalizado.

    Parâmetros
    ----------
    x_norm : sinal em ponto flutuante, fundo de escala = 1,0, forma (N,)
    fs     : taxa de amostragem em Hz
    """
    if x_norm.ndim != 1:
        raise ValueError("Esperado sinal mono com forma (N,)")
    n = x_norm.size
    media = float(np.mean(x_norm))
    rms = float(np.sqrt(np.mean(x_norm**2)))
    rms_ac = float(np.sqrt(np.mean((x_norm - media) ** 2)))
    pico = float(np.max(np.abs(x_norm)))
    return {
        "amostras": int(n),
        "fs_hz": int(fs),
        "duracao_s": n / fs,               # T_total = N / fs
        "minimo": float(np.min(x_norm)),
        "maximo": float(np.max(x_norm)),
        "pico": pico,
        "pico_dbfs": db20(pico),
        "nivel_dc": media,
        "rms": rms,
        "rms_dbfs": db20(rms),
        "rms_ac": rms_ac,
        "fator_crista": pico / rms if rms > 0 else float("inf"),
        "fator_crista_db": db20(pico / rms) if rms > 0 else float("inf"),
        "amostras_nulas": int(np.count_nonzero(x_norm == 0)),
        "nulas_no_inicio": comprimento_sequencia_nula(x_norm, do_inicio=True),
        "nulas_no_fim": comprimento_sequencia_nula(x_norm, do_inicio=False),
    }


def contar_extremos_inteiros(x_int: np.ndarray) -> dict:
    """Conta amostras nos valores extremos da representação inteira.

    Para int16, os extremos são -32768 e +32767. Muitas amostras nesses
    valores são um indício (não prova) de saturação (clipping).
    """
    if not np.issubdtype(x_int.dtype, np.integer):
        return {"no_minimo": None, "no_maximo": None}
    info = np.iinfo(x_int.dtype)
    return {
        "valor_minimo_repr": int(info.min),
        "valor_maximo_repr": int(info.max),
        "no_minimo": int(np.count_nonzero(x_int == info.min)),
        "no_maximo": int(np.count_nonzero(x_int == info.max)),
    }
