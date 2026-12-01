"""Estruturas digitais implementadas à mão (Fase 4c; PROMPT 2.4, itens O5-O8).

Cada estrutura realiza a mesma equação de diferenças (Fase 4b),
    y[n] = sum_{k=0}^{M} b_k x[n-k] - sum_{k=1}^{N} a_k y[n-k],
mas com uma organização diferente da memória (registradores de atraso z^-1).

FORMA DIRETA I (FD-I)
    Duas linhas de atraso: uma guarda as entradas passadas x[n-1..n-M]; a
    outra, as saídas passadas y[n-1..n-N]. A cada amostra:
        v = sum b_k x[n-k]          (parte não recursiva, "zeros")
        y = v - sum a_k y[n-k]      (parte recursiva, "polos")
    Memória: M + N registradores.

FORMA DIRETA II (FD-II, canônica)
    Troca a ordem dos dois blocos (sistema LTI: H = B * (1/A) = (1/A) * B),
    de modo que as duas linhas de atraso passam a guardar o MESMO sinal
    intermediário w[n] e podem ser fundidas:
        w[n] = x[n] - sum a_k w[n-k]    (polos primeiro)
        y[n] = sum b_k w[n-k]           (zeros depois)
    Memória: max(M, N) registradores — o mínimo possível (forma canônica).

CASCATA
    H(z) = g prod H_i(z): cada seção de 2ª (ou 1ª) ordem é realizada em FD-I
    ou FD-II e a saída de uma alimenta a próxima.

Os registradores são listas Python deslocadas explicitamente a cada amostra,
para que o código espelhe o diagrama de blocos. scipy.signal.lfilter/sosfilt
são usados só como referência nos testes e nas verificações.
"""

from __future__ import annotations

import numpy as np


def _coef(b, a):
    b = [float(v) for v in b]
    a = [float(v) for v in a]
    if abs(a[0] - 1.0) > 1e-15:
        raise ValueError("Normalize os coeficientes: a[0] deve ser 1.")
    return b, a


def forma_direta_1(b, a, x) -> np.ndarray:
    """Forma Direta I com registradores explícitos.

    rx[k-1] guarda x[n-k] (k = 1..M); ry[k-1] guarda y[n-k] (k = 1..N).
    """
    b, a = _coef(b, a)
    m, n_a = len(b) - 1, len(a) - 1
    rx = [0.0] * m          # linha de atraso das entradas
    ry = [0.0] * n_a        # linha de atraso das saídas
    b0, bk, ak = b[0], b[1:], a[1:]
    y = []
    for xn in np.asarray(x, float).tolist():
        v = b0 * xn
        for k in range(m):
            v += bk[k] * rx[k]
        yn = v
        for k in range(n_a):
            yn -= ak[k] * ry[k]
        # deslocamento dos registradores: x[n] e y[n] entram, os mais antigos saem
        if m:
            rx.pop()
            rx.insert(0, xn)
        if n_a:
            ry.pop()
            ry.insert(0, yn)
        y.append(yn)
    return np.array(y)


def forma_direta_2(b, a, x) -> np.ndarray:
    """Forma Direta II (canônica) com uma única linha de atraso.

    rw[k-1] guarda w[n-k] (k = 1..max(M, N)); coeficientes ausentes valem 0.
    """
    b, a = _coef(b, a)
    ordem = max(len(b), len(a)) - 1
    bk = b[1:] + [0.0] * (ordem - (len(b) - 1))
    ak = a[1:] + [0.0] * (ordem - (len(a) - 1))
    b0 = b[0]
    rw = [0.0] * ordem
    y = []
    for xn in np.asarray(x, float).tolist():
        wn = xn
        for k in range(ordem):          # realimentação (polos)
            wn -= ak[k] * rw[k]
        yn = b0 * wn
        for k in range(ordem):          # alimentação direta (zeros)
            yn += bk[k] * rw[k]
        if ordem:
            rw.pop()
            rw.insert(0, wn)
        y.append(yn)
    return np.array(y)


ESTRUTURAS = {"FD-I": forma_direta_1, "FD-II": forma_direta_2}


def _secao(linha):
    """Coeficientes (b, a) de uma linha sos, reduzindo seções de 1ª ordem."""
    b, a = list(linha[:3]), list(linha[3:])
    if b[2] == 0.0 and a[2] == 0.0:
        b, a = b[:2], a[:2]
    return b, a


def cascata(sos, ganho: float, x, estrutura: str = "FD-II") -> np.ndarray:
    """Cascata de seções, cada uma na estrutura indicada ('FD-I' ou 'FD-II')."""
    func = ESTRUTURAS[estrutura]
    sinal = np.asarray(x, float)
    for linha in np.asarray(sos, float):
        sinal = func(*_secao(linha), sinal)
    return ganho * sinal


def contagem_operacoes(b, a, estrutura: str) -> dict:
    """Operações por amostra e memória de uma realização em forma direta.

    Multiplicações: um produto por coeficiente não trivial (diferente de 0 e
    de 1); somas: (número de parcelas - 1); registradores: M + N (FD-I) ou
    max(M, N) (FD-II).
    """
    b = [float(v) for v in b]
    a = [float(v) for v in a]
    m, n_a = len(b) - 1, len(a) - 1
    prods = sum(1 for v in b if v not in (0.0, 1.0)) + sum(1 for v in a[1:] if v not in (0.0, 1.0))
    parcelas = sum(1 for v in b if v != 0.0) + sum(1 for v in a[1:] if v != 0.0)
    regs = m + n_a if estrutura == "FD-I" else max(m, n_a)
    return {"multiplicacoes": prods, "somas": parcelas - 1, "registradores": regs,
            "coeficientes": sum(1 for v in b if v != 0.0) + sum(1 for v in a[1:] if v != 0.0)}


def contagem_cascata(sos, ganho: float, estrutura: str) -> dict:
    """Soma a contagem das seções; o ganho conta 1 multiplicação se g != 1."""
    tot = {"multiplicacoes": 0, "somas": 0, "registradores": 0, "coeficientes": 0}
    for linha in np.asarray(sos, float):
        c = contagem_operacoes(*_secao(linha), estrutura)
        for k in tot:
            tot[k] += c[k]
    if abs(ganho - 1.0) > 1e-12:
        tot["multiplicacoes"] += 1
        tot["coeficientes"] += 1
    return tot


def ganho_maximo_no_interno(a, pontos: int = 20001) -> float:
    """max |1/A(e^jw)|: ganho de x[n] até o nó interno w[n] da FD-II.

    Na FD-II o sinal w = x/A(z) passa primeiro pelos polos; com polos perto
    do círculo unitário esse ganho é alto (relevante em ponto fixo).
    """
    w = np.linspace(0, np.pi, pontos)
    zi = np.exp(-1j * w)
    return float(np.max(1.0 / np.abs(np.polyval(np.asarray(a, float)[::-1], zi))))
