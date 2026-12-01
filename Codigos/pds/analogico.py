"""Projeto de filtros analógicos (Fase 3; PROMPT 2.3).

Todo o cálculo é feito explicitamente, a partir das fórmulas clássicas:

  1. Ordem mínima a partir das especificações (Ap, As e razão de
     seletividade) para Butterworth, Chebyshev I, Chebyshev II e elíptico.
  2. Polos e zeros do protótipo passa-baixas normalizado.
  3. Transformação de frequência: passa-baixas -> passa-baixas (s -> s/W0)
     ou passa-baixas -> passa-altas (s -> W0/s).
  4. H(s) na forma de polos, zeros e ganho (zpk), em polinômios e em
     produto de seções de 2ª ordem.
  5. Resposta em frequência H(jW) e atraso de grupo (forma analítica).

As funções de scipy.signal (buttord, cheb1ord, buttap, cheb1ap, lp2hp_zpk,
freqs_zpk...) são usadas apenas nos testes, como referência de conferência.

Notação (documentacao/PLANEJAMENTO_FASE0.md, Seção 4.1):
  F em Hz e W = 2*pi*F em rad/s (tempo contínuo). Ap = atenuação máxima na
  banda passante (dB); As = atenuação mínima na banda de rejeição (dB).
  Atenuação A(W) = -20 log10 |H(jW)|, em dB (positiva quando atenua).
"""

from __future__ import annotations

import numpy as np
from scipy import special
from scipy.optimize import brentq

APROXIMACOES = ("butterworth", "chebyshev1", "chebyshev2")
TIPOS = ("passa-baixas", "passa-altas")


# ---------------------------------------------------------------------------
# 1. Grandezas auxiliares
# ---------------------------------------------------------------------------
def epsilon(a_db: float) -> float:
    """Parâmetro de ondulação: eps = sqrt(10^(A/10) - 1).

    Para A = Ap, |H|^2 = 1/(1 + eps^2) na borda da banda passante.
    """
    return float(np.sqrt(10.0 ** (a_db / 10.0) - 1.0))


def razao_seletividade(tipo: str, w_p: float, w_st: float) -> float:
    """Razão entre as bordas no protótipo passa-baixas normalizado (> 1).

    Passa-baixas: W_st/W_p. Passa-altas: W_p/W_st (a transformação
    s -> W0/s inverte o eixo de frequência).
    """
    _validar_tipo(tipo)
    r = w_st / w_p if tipo == "passa-baixas" else w_p / w_st
    if r <= 1.0:
        raise ValueError("Bordas incoerentes com o tipo de filtro (razão <= 1).")
    return float(r)


def frequencia_predistorcida(f_hz, fs: float):
    """F' = (fs/pi) tan(pi f/fs): frequência analógica que a bilinear leva a f.

    Dedução em PLANEJAMENTO_FASE0.md, Seção 4.4 (W = (2/T) tan(w/2)).
    """
    f_hz = np.asarray(f_hz, dtype=float)
    if np.any(f_hz < 0) or np.any(f_hz >= fs / 2):
        raise ValueError("A frequência deve estar em [0, fs/2).")
    return fs / np.pi * np.tan(np.pi * f_hz / fs)


# ---------------------------------------------------------------------------
# 2. Ordem mínima
# ---------------------------------------------------------------------------
def ordem_butterworth(a_p: float, a_s: float, razao: float) -> tuple[float, int]:
    """N >= log10[(10^(As/10)-1)/(10^(Ap/10)-1)] / (2 log10 razao).

    Vem de |H(jW)|^2 = 1/(1 + (W/Wc)^(2N)) aplicada nas duas bordas.
    Devolve (valor real da fórmula, menor inteiro que a satisfaz).
    """
    n_real = np.log10((10 ** (a_s / 10) - 1) / (10 ** (a_p / 10) - 1)) / (2 * np.log10(razao))
    return float(n_real), int(np.ceil(n_real - 1e-12))


def ordem_chebyshev(a_p: float, a_s: float, razao: float) -> tuple[float, int]:
    """N >= arccosh(eps_s/eps_p) / arccosh(razao) (Chebyshev I e II).

    Vem de |H|^2 = 1/(1 + eps^2 T_N^2(W)) e de T_N(x) = cosh(N arccosh x)
    para x > 1. O tipo II tem a mesma ordem, pois sua função de módulo é
    obtida do tipo I pela troca W -> 1/W.
    """
    n_real = np.arccosh(epsilon(a_s) / epsilon(a_p)) / np.arccosh(razao)
    return float(n_real), int(np.ceil(n_real - 1e-12))


def ordem_eliptica(a_p: float, a_s: float, razao: float) -> tuple[float, int]:
    """N >= K(k) K'(k1) / (K'(k) K(k1)), com k = 1/razao e k1 = eps_p/eps_s.

    K é a integral elíptica completa de 1ª espécie e K'(x) = K(sqrt(1-x^2)).
    scipy.special.ellipk recebe o parâmetro m = k^2.
    """
    k = 1.0 / razao
    k1 = epsilon(a_p) / epsilon(a_s)
    n_real = (special.ellipk(k**2) * special.ellipk(1 - k1**2)) / (
        special.ellipk(1 - k**2) * special.ellipk(k1**2))
    return float(n_real), int(np.ceil(n_real - 1e-12))


# ---------------------------------------------------------------------------
# 3. Protótipos passa-baixas normalizados
# ---------------------------------------------------------------------------
def _angulos(n: int) -> np.ndarray:
    """theta_k = (2k - 1) pi / (2N), k = 1..N."""
    k = np.arange(1, n + 1)
    return (2 * k - 1) * np.pi / (2 * n)


def prototipo_butterworth(n: int):
    """Polos de Butterworth com Wc = 1 rad/s (sem zeros finitos).

    Os polos são as raízes de 1 + (-s^2)^N = 0 no semiplano esquerdo:
        p_k = -sin(theta_k) + j cos(theta_k),
    igualmente espaçados sobre o círculo unitário. Ganho: H(0) = 1.
    """
    th = _angulos(n)
    p = -np.sin(th) + 1j * np.cos(th)
    k = float(np.real(np.prod(-p)))
    return np.array([], dtype=complex), p, k


def _polos_chebyshev(n: int, eps: float) -> np.ndarray:
    """Polos de Chebyshev I (borda da banda passante em W = 1):

        mu = asinh(1/eps)/N
        p_k = -sinh(mu) sin(theta_k) + j cosh(mu) cos(theta_k),

    situados sobre uma elipse de semieixos sinh(mu) e cosh(mu).
    """
    th = _angulos(n)
    mu = np.arcsinh(1.0 / eps) / n
    return -np.sinh(mu) * np.sin(th) + 1j * np.cosh(mu) * np.cos(th)


def prototipo_chebyshev1(n: int, a_p: float):
    """Chebyshev I normalizado na borda da banda passante (W_p = 1).

    Ondulação de Ap dB na banda passante. Ganho: H(0) = 1 para N ímpar e
    H(0) = 1/sqrt(1 + eps^2) para N par (a curva começa num vale).
    """
    eps = epsilon(a_p)
    p = _polos_chebyshev(n, eps)
    k = float(np.real(np.prod(-p)))
    if n % 2 == 0:
        k /= np.sqrt(1 + eps**2)
    return np.array([], dtype=complex), p, k


def prototipo_chebyshev2(n: int, a_s: float):
    """Chebyshev II (inverso) normalizado na borda da banda de rejeição (W_st = 1).

    |H(jW)|^2 = eps^2 T_N^2(1/W) / (1 + eps^2 T_N^2(1/W)), eps = 1/sqrt(10^(As/10)-1).
      * polos: inversos dos polos de Chebyshev I calculados com 1/eps
        -> p_k = 1 / [-sinh(mu) sin(theta_k) + j cosh(mu) cos(theta_k)],
           mu = asinh(sqrt(10^(As/10)-1))/N;
      * zeros sobre o eixo imaginário, onde T_N(1/W) = 0:
        z_k = j / cos(theta_k)  (para N ímpar, theta = pi/2 dá zero no infinito).
    Banda passante monotônica; ondulação de igual amplitude (As) na rejeição.
    Ganho: H(0) = 1.
    """
    eps_inv = epsilon(a_s)  # = 1/eps do tipo II
    p = 1.0 / _polos_chebyshev(n, 1.0 / eps_inv)
    th = _angulos(n)
    c = np.cos(th)
    finitos = np.abs(c) > 1e-12
    z = 1j / c[finitos]
    k = float(np.real(np.prod(-p) / np.prod(-z)))
    return z, p, k


def prototipo(aproximacao: str, n: int, a_p: float, a_s: float):
    """Despacha para o protótipo da aproximação escolhida."""
    if aproximacao == "butterworth":
        return prototipo_butterworth(n)
    if aproximacao == "chebyshev1":
        return prototipo_chebyshev1(n, a_p)
    if aproximacao == "chebyshev2":
        return prototipo_chebyshev2(n, a_s)
    raise ValueError(f"Aproximação desconhecida: {aproximacao}")


# ---------------------------------------------------------------------------
# 4. Transformações de frequência
# ---------------------------------------------------------------------------
def pb_para_pb(z, p, k, w0: float):
    """Passa-baixas -> passa-baixas: s -> s/W0.

    Escala raízes por W0; ganho k' = k W0^(n_p - n_z), para manter H(0).
    """
    z, p = np.asarray(z, complex), np.asarray(p, complex)
    return w0 * z, w0 * p, float(k * w0 ** (len(p) - len(z)))


def pb_para_pa(z, p, k, w0: float):
    """Passa-baixas -> passa-altas: s -> W0/s.

    Cada raiz r vira W0/r; surgem (n_p - n_z) zeros na origem; o ganho
    k' = k Re[prod(-z)/prod(-p)] faz H(j inf) igual ao H(0) do protótipo.
    """
    z, p = np.asarray(z, complex), np.asarray(p, complex)
    grau = len(p) - len(z)
    z_novo = np.concatenate([w0 / z, np.zeros(grau, complex)])
    p_novo = w0 / p
    k_novo = float(k * np.real(np.prod(-z) / np.prod(-p)))
    return z_novo, p_novo, k_novo


# ---------------------------------------------------------------------------
# 5. Resposta em frequência e atraso de grupo
# ---------------------------------------------------------------------------
def resposta_frequencia(z, p, k, w) -> np.ndarray:
    """H(jW) = k prod(jW - z_i) / prod(jW - p_i), W em rad/s."""
    s = 1j * np.atleast_1d(np.asarray(w, dtype=float))
    z, p = np.asarray(z, complex), np.asarray(p, complex)
    # Zeros e polos são aplicados INTERCALADOS (h *= (s - z_i)/(s - p_i)):
    # o resultado é o mesmo, mas os valores intermediários ficam limitados.
    # Com produtos separados, |s|^N transbordaria para W muito grande (ex.:
    # frequência pré-distorcida perto de fs/2) e ordens altas.
    h = np.ones_like(s) * k
    for i in range(max(len(z), len(p))):
        if i < len(z):
            h = h * (s - z[i])
        if i < len(p):
            h = h / (s - p[i])
    return h


def atenuacao_db(z, p, k, w) -> np.ndarray:
    """A(W) = -20 log10 |H(jW)| (dB)."""
    return -20.0 * np.log10(np.abs(resposta_frequencia(z, p, k, w)))


def atraso_grupo(z, p, k, w) -> np.ndarray:
    """tau(W) = -d arg H(jW)/dW, em segundos, de forma analítica.

    Cada polo p = sigma + j w_p (sigma < 0) contribui com
        (-sigma) / (sigma^2 + (W - w_p)^2);
    cada zero contribui com o mesmo termo, de sinal oposto. Zeros sobre o
    eixo imaginário (sigma = 0) só produzem um salto de pi na fase, sem
    contribuição fora do próprio zero.
    """
    w = np.atleast_1d(np.asarray(w, dtype=float))
    tau = np.zeros_like(w)
    for pi_ in np.asarray(p, complex):
        tau += -pi_.real / (pi_.real**2 + (w - pi_.imag) ** 2)
    for zi in np.asarray(z, complex):
        if abs(zi.real) > 0:
            tau -= -zi.real / (zi.real**2 + (w - zi.imag) ** 2)
    return tau


def frequencia_atenuacao(z, p, k, a_alvo_db: float, w_a: float, w_b: float) -> float:
    """W (rad/s) entre w_a e w_b onde A(W) = a_alvo_db (ex.: 3,01 dB de corte)."""
    return float(brentq(lambda w: atenuacao_db(z, p, k, w)[0] - a_alvo_db, w_a, w_b, xtol=1e-10))


# ---------------------------------------------------------------------------
# 6. Representações de H(s)
# ---------------------------------------------------------------------------
def zpk_para_polinomios(z, p, k):
    """H(s) = B(s)/A(s), coeficientes em potências decrescentes de s (A mônico)."""
    b = np.real(k * np.poly(np.asarray(z, complex))) if len(z) else np.array([float(k)])
    a = np.real(np.poly(np.asarray(p, complex)))
    return np.atleast_1d(b), a


def _separar(r, tol=1e-9):
    """Raízes complexas (um representante com Im > 0) e raízes reais."""
    r = np.asarray(r, complex)
    escala = np.maximum(np.abs(r), 1.0)
    reais = np.real(r[np.abs(r.imag) <= tol * escala])
    complexas = r[r.imag > tol * escala]
    return list(complexas), list(reais)


def secoes_segunda_ordem(z, p, k):
    """Fatora H(s) = k prod_i N_i(s)/D_i(s) em seções reais de 1ª e 2ª ordem.

    D_i(s) = s^2 - 2 Re(p) s + |p|^2 para cada par de polos conjugados, ou
    s - p para um polo real. Cada par de polos (do maior Q para o menor)
    recebe o par de zeros conjugados mais próximo; na falta deles, até dois
    zeros reais. Devolve (lista de seções, ganho k), com cada seção
    {'num': [b2, b1, b0], 'den': [a2, a1, a0], 'f0_hz', 'q', 'fz_hz'}.
    """
    pc, pr = _separar(p)
    zc, zr = _separar(z)
    pc.sort(key=lambda r: abs(r) / (-2 * r.real), reverse=True)  # Q decrescente
    secoes = []

    def _tomar_zeros(polo, n_max):
        nonlocal zc, zr
        if zc and n_max == 2:
            i = int(np.argmin([abs(zz - polo) for zz in zc]))
            zz = zc.pop(i)
            return [1.0, -2 * zz.real, abs(zz) ** 2], abs(zz) / (2 * np.pi)
        tomados = []
        while zr and len(tomados) < n_max:
            i = int(np.argmin([abs(r - polo) for r in zr]))
            tomados.append(zr.pop(i))
        coef = np.real(np.poly(tomados)) if tomados else np.array([1.0])
        num = np.concatenate([np.zeros(3 - len(coef)), coef])
        return list(num), None

    for polo in pc:
        num, fz = _tomar_zeros(polo, 2)
        a1, a0 = -2 * polo.real, abs(polo) ** 2
        secoes.append({"num": [float(v) for v in num], "den": [1.0, float(a1), float(a0)],
                       "f0_hz": float(np.sqrt(a0) / (2 * np.pi)), "q": float(np.sqrt(a0) / a1),
                       "fz_hz": fz})
    for polo in pr:
        num, _ = _tomar_zeros(polo, 1)
        secoes.append({"num": [float(v) for v in num], "den": [0.0, 1.0, float(-polo)],
                       "f0_hz": float(-polo / (2 * np.pi)), "q": None, "fz_hz": None})
    if zc or zr:
        raise ValueError("Sobraram zeros sem polo associado (H(s) imprópria).")
    secoes.sort(key=lambda s: s["f0_hz"])
    return secoes, float(k)


def normalizar_secoes(secoes, k, tipo: str):
    """Redistribui o ganho para que cada seção tenha ganho unitário na banda passante.

    Passa-baixas: N_i(0)/D_i(0) = 1 (ganho em F = 0).
    Passa-altas:  N_i/D_i -> 1 quando F -> infinito (razão dos coeficientes
    de maior grau). O ganho residual devolvido é k dividido pelo produto dos
    fatores aplicados (= ganho da banda passante do filtro completo).
    """
    _validar_tipo(tipo)
    novas, residual = [], float(k)
    for sec in secoes:
        num, den = np.array(sec["num"], float), np.array(sec["den"], float)
        if tipo == "passa-baixas":
            fator = den[-1] / num[-1]
        else:
            g_num = num[np.nonzero(num)[0][0]]
            g_den = den[np.nonzero(den)[0][0]]
            fator = g_den / g_num
        nova = dict(sec)
        nova["num"] = [float(v) for v in num * fator]
        novas.append(nova)
        residual /= fator
    return novas, float(residual)


def resposta_secoes(secoes, k, w) -> np.ndarray:
    """H(jW) calculada pelo produto das seções (conferência da fatoração)."""
    s = 1j * np.atleast_1d(np.asarray(w, dtype=float))
    h = np.ones_like(s) * k
    for sec in secoes:
        h = h * np.polyval(sec["num"], s) / np.polyval(sec["den"], s)
    return h


# ---------------------------------------------------------------------------
# 7. Projeto completo a partir das especificações
# ---------------------------------------------------------------------------
def projetar(tipo: str, aproximacao: str, f_p: float, f_st: float,
             a_p: float, a_s: float, n: int | None = None) -> dict:
    """Projeta H(s) que atende (f_p, f_st, Ap, As), com f em Hz.

    Escolha da frequência de escala W0 (onde a especificação é atendida
    com igualdade; a folga do arredondamento de N vai para a outra borda):
      * Butterworth: igualdade na banda passante, W0 = W_p eps_p^(-1/N)
        (PB) ou W_p eps_p^(1/N) (PA);
      * Chebyshev I: igualdade na banda passante, W0 = W_p;
      * Chebyshev II: igualdade na banda de rejeição, W0 = W_st.
    """
    _validar_tipo(tipo)
    w_p, w_st = 2 * np.pi * f_p, 2 * np.pi * f_st
    r = razao_seletividade(tipo, w_p, w_st)
    calc = ordem_butterworth if aproximacao == "butterworth" else ordem_chebyshev
    n_real, n_min = calc(a_p, a_s, r)
    n = n_min if n is None else n
    z0, p0, k0 = prototipo(aproximacao, n, a_p, a_s)
    if aproximacao == "butterworth":
        e = epsilon(a_p) ** (1.0 / n)
        w0 = w_p / e if tipo == "passa-baixas" else w_p * e
    elif aproximacao == "chebyshev1":
        w0 = w_p
    else:
        w0 = w_st
    transf = pb_para_pb if tipo == "passa-baixas" else pb_para_pa
    z, p, k = transf(z0, p0, k0, w0)
    return {"tipo": tipo, "aproximacao": aproximacao, "f_p_hz": f_p, "f_st_hz": f_st,
            "a_p_db": a_p, "a_s_db": a_s, "razao": r, "n_real": n_real, "n": n,
            "w0_rad_s": float(w0), "prototipo": (z0, p0, k0), "zpk": (z, p, k)}


def verificar_mascara(z, p, k, tipo: str, f_p: float, f_st: float, a_p: float,
                      a_s: float, f_max: float, pontos: int = 20001) -> dict:
    """Confere a máscara em toda a banda (grade densa) e nas bordas.

    Banda passante: [0, f_p] (PB) ou [f_p, f_max] (PA): A(F) <= Ap.
    Banda de rejeição: [f_st, f_max] (PB) ou [0, f_st] (PA): A(F) >= As.
    """
    if tipo == "passa-baixas":
        f_pass, f_rej = np.linspace(0, f_p, pontos), np.linspace(f_st, f_max, pontos)
    else:
        f_pass, f_rej = np.linspace(f_p, f_max, pontos), np.linspace(1e-3, f_st, pontos)
    a_pass = atenuacao_db(z, p, k, 2 * np.pi * f_pass)
    a_rej = atenuacao_db(z, p, k, 2 * np.pi * f_rej)
    a_fp = float(atenuacao_db(z, p, k, 2 * np.pi * f_p)[0])
    a_fst = float(atenuacao_db(z, p, k, 2 * np.pi * f_st)[0])
    tol = 1e-9
    return {"a_fp_db": a_fp, "a_fst_db": a_fst,
            "a_max_passante_db": float(a_pass.max()), "a_min_rejeicao_db": float(a_rej.min()),
            "atende": bool(a_pass.max() <= a_p + tol and a_rej.min() >= a_s - tol)}


def _validar_tipo(tipo: str) -> None:
    if tipo not in TIPOS:
        raise ValueError(f"Tipo desconhecido: {tipo}. Use {TIPOS}.")
