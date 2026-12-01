"""Equações de diferenças (Fase 4b; PROMPT 2.4, item O4).

A partir de H(z) = B(z)/A(z), com a0 = 1, a transformada Z inversa de
A(z) Y(z) = B(z) X(z) dá a equação de diferenças (PLANEJAMENTO_FASE0.md, Seção 4.6):

    y[n] = sum_{k=0}^{M} b_k x[n-k] - sum_{k=1}^{N} a_k y[n-k],

com condições iniciais nulas (x[n] = y[n] = 0 para n < 0: sistema em repouso).

Duas formas são implementadas aqui, literalmente, em laço amostra a amostra:
  * GLOBAL: uma única equação de ordem N, com os coeficientes de B(z) e A(z)
    expandidos;
  * POR SEÇÃO: uma equação de 2ª (ou 1ª) ordem por seção,
        y_i[n] = b0 x_i[n] + b1 x_i[n-1] + b2 x_i[n-2] - a1 y_i[n-1] - a2 y_i[n-2],
    encadeadas (x_{i+1}[n] = y_i[n]) e multiplicadas pelo ganho g no fim.

Estas funções implementam a EQUAÇÃO (somatórios sobre as amostras passadas
de x e y). As ESTRUTURAS digitais com registradores de atraso explícitos
(Formas Diretas I e II) são a Fase 4c, em `estruturas.py`.
scipy.signal.lfilter e sosfilt são usados só como referência nos testes.
"""

from __future__ import annotations

import numpy as np


def equacao_diferencas(b, a, x) -> np.ndarray:
    """y[n] = sum b_k x[n-k] - sum_{k>=1} a_k y[n-k], em laço; exige a[0] = 1.

    Implementação literal com listas Python (mais rápida que indexar arrays
    numpy elemento a elemento).
    """
    b = [float(v) for v in b]
    a = [float(v) for v in a]
    if abs(a[0] - 1.0) > 1e-15:
        raise ValueError("Normalize os coeficientes: a[0] deve ser 1.")
    xs = [float(v) for v in np.asarray(x, float)]
    m, n_a = len(b), len(a)
    y = [0.0] * len(xs)
    for n in range(len(xs)):
        acc = 0.0
        for k in range(m):           # parte não recursiva (MA): entradas atuais e passadas
            if n - k < 0:
                break
            acc += b[k] * xs[n - k]
        for k in range(1, n_a):      # parte recursiva (AR): saídas passadas
            if n - k < 0:
                break
            acc -= a[k] * y[n - k]
        y[n] = acc
    return np.array(y)


def equacao_diferencas_secoes(sos, ganho: float, x) -> np.ndarray:
    """Aplica a equação de 2ª (ou 1ª) ordem de cada seção, em cascata.

    sos: linhas [b0, b1, b2, 1, a1, a2]; seções de 1ª ordem têm b2 = a2 = 0
    (os termos nulos são removidos, reduzindo a memória da seção a 1 amostra).
    """
    sinal = np.asarray(x, float)
    for linha in np.asarray(sos, float):
        b, a = linha[:3], linha[3:]
        if b[2] == 0.0 and a[2] == 0.0:
            b, a = b[:2], a[:2]
        sinal = equacao_diferencas(b, a, sinal)
    return ganho * sinal


def impulso(n: int) -> np.ndarray:
    """delta[n]: 1 em n = 0 e 0 nas demais amostras."""
    d = np.zeros(n)
    d[0] = 1.0
    return d


def amplitude_fase_senoide(y, f_hz: float, fs: float, inicio: int):
    """Amplitude e fase de y[n] ~ A cos(w n + phi) a partir da amostra `inicio`.

    Ajuste por mínimos quadrados em cos e sen da frequência conhecida
    (regime permanente, depois do transitório). Devolve (A, phi em rad).
    """
    y = np.asarray(y, float)[inicio:]
    n = np.arange(inicio, inicio + len(y))
    w = 2 * np.pi * f_hz / fs
    m = np.column_stack([np.cos(w * n), np.sin(w * n)])
    (c, s), *_ = np.linalg.lstsq(m, y, rcond=None)
    # c cos + s sen = A cos(w n + phi), com A cos(phi) = c e A sen(phi) = -s
    return float(np.hypot(c, s)), float(np.arctan2(-s, c))


def amostras_ate_decair(polos, limiar: float = 1e-12) -> int:
    """Número de amostras para o modo mais lento (maior |p|) cair a `limiar`:
    |p|^n = limiar -> n = ln(limiar)/ln|p|."""
    r = float(np.max(np.abs(np.asarray(polos, complex))))
    if r >= 1:
        raise ValueError("Sistema instável ou marginalmente estável: a resposta não decai.")
    return int(np.ceil(np.log(limiar) / np.log(r)))


def latex_equacao_secao(linha, indice: int, casas: int = 6) -> str:
    """Equação de diferenças de uma seção, com os coeficientes numéricos, em LaTeX."""
    b0, b1, b2, _, a1, a2 = (float(v) for v in linha)

    def termo(coef, sinal_var, atraso, primeiro=False):
        v = f"{abs(coef):.{casas}f}".replace(".", "{,}")
        sinal = "-" if coef < 0 else ("" if primeiro else "+")
        arg = "n" if atraso == 0 else f"n-{atraso}"
        return f"{sinal} {v}\\,{sinal_var}_{{{indice}}}[{arg}]".strip()

    partes = [termo(b0, "x", 0, True), termo(b1, "x", 1)]
    if b2 != 0.0 or a2 != 0.0:
        partes.append(termo(b2, "x", 2))
    partes.append(termo(-a1, "y", 1))
    if a2 != 0.0:
        partes.append(termo(-a2, "y", 2))
    return f"y_{{{indice}}}[n] = " + " ".join(partes)
