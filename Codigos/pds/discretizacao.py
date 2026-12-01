"""Discretização pela transformação bilinear (Fase 4a; PROMPT 2.4).

Transformação (PLANEJAMENTO_FASE0.md, Seção 4.4):

    s = K (1 - z^-1)/(1 + z^-1),   K = 2/T = 2 fs.

O filtro discretizado é o filtro analógico PRÉ-DISTORCIDO H'_a(s) da Fase 3
(bordas F' = (fs/pi) tan(pi f/fs)); por isso aqui se usa K = 2 fs, sem nova
pré-distorção.

Conteúdo:
  * deducao_simbolica(): substituição bilinear numa seção genérica de 2ª e de
    1ª ordem (sympy), mapeamento de frequências e condição de estabilidade;
  * bilinear_secao(): fórmulas fechadas resultantes, aplicadas a cada seção;
  * bilinear_zpk(): mapeamento de polos, zeros e ganho z = (K + s)/(K - s);
  * cascata e polinômios de H(z); resposta H(e^jw).

scipy.signal.bilinear e bilinear_zpk são usados só nos testes, como referência.
Convenção dos coeficientes digitais (potências de z^-1, a0 = 1):

    H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# 1. Desenvolvimento simbólico (O2)
# ---------------------------------------------------------------------------
def deducao_simbolica() -> dict:
    """Deduz com sympy os coeficientes digitais de seções genéricas.

    Seção analógica de 2ª ordem:
        H(s) = (B2 s^2 + B1 s + B0) / (A2 s^2 + A1 s + A0).
    Substitui-se s = K (1 - w)/(1 + w), com w = z^-1, e multiplicam-se
    numerador e denominador por (1 + w)^2, que elimina as frações. Os
    coeficientes de w^0, w^1 e w^2 são normalizados pelo termo
    independente do denominador (a0 = 1).

    Também deduz: a seção de 1ª ordem (multiplicação por (1 + w)); o
    mapeamento z = e^{jw} -> s = j K tan(w/2); e a condição de estabilidade
    |z|^2 < 1 <=> sigma < 0 a partir de z = (K + s)/(K - s).
    Devolve as expressões sympy e suas formas LaTeX.
    """
    import sympy as sp

    w, K = sp.symbols("w K", positive=True)
    B0, B1, B2, A0, A1, A2 = sp.symbols("B0 B1 B2 A0 A1 A2", real=True)
    s_bil = K * (1 - w) / (1 + w)

    def _coeficientes(num_s, den_s, grau):
        fator = (1 + w) ** grau
        num = sp.expand(sp.cancel(num_s.subs(sp.Symbol("s"), s_bil) * fator))
        den = sp.expand(sp.cancel(den_s.subs(sp.Symbol("s"), s_bil) * fator))
        n = [sp.factor(num.coeff(w, i)) for i in range(grau + 1)]
        d = [sp.factor(den.coeff(w, i)) for i in range(grau + 1)]
        return n, d

    s = sp.Symbol("s")
    n2, d2 = _coeficientes(B2 * s**2 + B1 * s + B0, A2 * s**2 + A1 * s + A0, 2)
    n1, d1 = _coeficientes(B1 * s + B0, A1 * s + A0, 1)
    seg = {f"b{i}": sp.simplify(n2[i] / d2[0]) for i in range(3)}
    seg.update({f"a{i}": sp.simplify(d2[i] / d2[0]) for i in (1, 2)})
    pri = {f"b{i}": sp.simplify(n1[i] / d1[0]) for i in range(2)}
    pri["a1"] = sp.simplify(d1[1] / d1[0])

    # Mapeamento de frequências: s avaliado em z = e^{j omega}
    om = sp.symbols("omega", real=True)
    s_circ = sp.simplify(sp.expand_complex(
        sp.simplify((K * (1 - sp.exp(-sp.I * om)) / (1 + sp.exp(-sp.I * om))).rewrite(sp.tan))))
    # Estabilidade: z = (K + s)/(K - s), s = sigma + j Omega
    sig, Om = sp.symbols("sigma Omega", real=True)
    num_z, den_z = K + sig + sp.I * Om, K - sig - sp.I * Om
    mod2_num = sp.expand(num_z * sp.conjugate(num_z))
    mod2_den = sp.expand(den_z * sp.conjugate(den_z))
    diferenca = sp.factor(sp.expand(mod2_num - mod2_den))  # |z|^2 < 1 <=> diferença < 0

    latex = {f"segunda_ordem_{k}": sp.latex(v) for k, v in seg.items()}
    latex.update({f"primeira_ordem_{k}": sp.latex(v) for k, v in pri.items()})
    latex["denominador_D0_segunda_ordem"] = sp.latex(d2[0])
    latex["s_no_circulo_unitario"] = sp.latex(s_circ)
    latex["modulo_z_quadrado_num_menos_den"] = sp.latex(diferenca)
    return {"segunda_ordem": seg, "primeira_ordem": pri, "D0": d2[0], "s_circulo": s_circ,
            "estabilidade_diferenca": diferenca, "simbolos": {"K": K, "w": w, "omega": om,
            "sigma": sig, "Omega": Om, "B": (B0, B1, B2), "A": (A0, A1, A2)}, "latex": latex}


# ---------------------------------------------------------------------------
# 2. Fórmulas fechadas (resultado da dedução) — O3
# ---------------------------------------------------------------------------
def bilinear_secao(num_s, den_s, fs: float):
    """Discretiza uma seção analógica de 1ª ou 2ª ordem.

    num_s = [B2, B1, B0] e den_s = [A2, A1, A0] (potências decrescentes de s);
    A2 = B2 = 0 indica seção de 1ª ordem. Com K = 2 fs:

    2ª ordem:  D0 = A2 K^2 + A1 K + A0
               b0 = (B2 K^2 + B1 K + B0)/D0,  b1 = 2(B0 - B2 K^2)/D0,
               b2 = (B2 K^2 - B1 K + B0)/D0,
               a1 = 2(A0 - A2 K^2)/D0,        a2 = (A2 K^2 - A1 K + A0)/D0.
    1ª ordem:  D0 = A1 K + A0
               b0 = (B1 K + B0)/D0,  b1 = (B0 - B1 K)/D0,  a1 = (A0 - A1 K)/D0.

    A seção de 1ª ordem é tratada à parte: aplicar a fórmula de 2ª ordem com
    A2 = B2 = 0 criaria um polo e um zero redundantes em z = -1.
    Devolve (b, a) com a[0] = 1, em potências de z^-1.
    """
    B2, B1, B0 = (float(v) for v in num_s)
    A2, A1, A0 = (float(v) for v in den_s)
    K = 2.0 * fs
    if A2 == 0.0:
        if B2 != 0.0:
            raise ValueError("Seção imprópria: grau do numerador maior que o do denominador.")
        D0 = A1 * K + A0
        b = np.array([B1 * K + B0, B0 - B1 * K]) / D0
        a = np.array([1.0, (A0 - A1 * K) / D0])
        return b, a
    D0 = A2 * K**2 + A1 * K + A0
    b = np.array([B2 * K**2 + B1 * K + B0, 2 * (B0 - B2 * K**2), B2 * K**2 - B1 * K + B0]) / D0
    a = np.array([1.0, 2 * (A0 - A2 * K**2) / D0, (A2 * K**2 - A1 * K + A0) / D0])
    return b, a


def bilinear_zpk(z, p, k, fs: float):
    """Mapeia polos, zeros e ganho: z_d = (K + s)/(K - s), K = 2 fs.

    De s = K (z - 1)/(z + 1) vem z = (K + s)/(K - s). Os (n_p - n_z) zeros de
    H(s) no infinito vão para z = -1 (frequência de Nyquist). O ganho
    k_d = k Re[prod(K - z_i)/prod(K - p_i)] mantém H(e^{j0}) = H(j0).
    """
    z, p = np.asarray(z, complex), np.asarray(p, complex)
    K = 2.0 * fs
    zd = (K + z) / (K - z)
    pd = (K + p) / (K - p)
    zd = np.concatenate([zd, -np.ones(len(p) - len(z), complex)])
    kd = float(k * np.real(np.prod(K - z) / np.prod(K - p)))
    return zd, pd, kd


def cascata_bilinear(secoes, ganho: float, fs: float):
    """Discretiza seção a seção. Devolve (sos, ganho).

    sos: matriz L x 6 com linhas [b0, b1, b2, 1, a1, a2] (formato usual de
    seções de 2ª ordem; seções de 1ª ordem têm b2 = a2 = 0). O ganho
    analógico não muda: a bilinear leva F = 0 em z = 1 e F -> inf em z = -1,
    preservando o ganho unitário de cada seção normalizada na banda passante.
    """
    linhas = []
    for sec in secoes:
        b, a = bilinear_secao(sec["num"], sec["den"], fs)
        b3 = np.concatenate([b, np.zeros(3 - len(b))])
        a3 = np.concatenate([a, np.zeros(3 - len(a))])
        linhas.append(np.concatenate([b3, a3]))
    return np.array(linhas), float(ganho)


def sos_para_polinomios(sos, ganho: float = 1.0):
    """Expande H(z) = ganho * prod B_i(z)/A_i(z) em B(z)/A(z) (convolução).

    Coeficientes em potências de z^-1; seções de 1ª ordem contribuem com
    grau 1 (zeros finais removidos), de modo que o grau total = ordem do filtro.
    """
    b, a = np.array([float(ganho)]), np.array([1.0])
    for linha in np.asarray(sos, float):
        bi, ai = linha[:3], linha[3:]
        if ai[2] == 0.0 and bi[2] == 0.0:
            bi, ai = bi[:2], ai[:2]
        b, a = np.convolve(b, bi), np.convolve(a, ai)
    return b, a


def raizes_sos(sos):
    """Polos e zeros de cada seção.

    b0 + b1 z^-1 + b2 z^-2 = 0, multiplicado por z^2, vira b0 z^2 + b1 z + b2 = 0;
    logo as raízes em z saem de np.roots([b0, b1, b2]).
    """
    zeros, polos = [], []
    for linha in np.asarray(sos, float):
        bi, ai = np.trim_zeros(linha[:3], "b"), np.trim_zeros(linha[3:], "b")
        if len(bi) > 1:
            zeros.extend(np.roots(bi))
        if len(ai) > 1:
            polos.extend(np.roots(ai))
    return np.array(zeros, complex), np.array(polos, complex)


def resposta_z(b, a, omega) -> np.ndarray:
    """H(e^{jw}) = B(e^{jw})/A(e^{jw}), coeficientes em potências de z^-1."""
    zi = np.exp(-1j * np.atleast_1d(np.asarray(omega, float)))
    return np.polyval(np.asarray(b)[::-1], zi) / np.polyval(np.asarray(a)[::-1], zi)


def resposta_sos(sos, ganho: float, omega) -> np.ndarray:
    """H(e^{jw}) pelo produto das seções."""
    h = np.ones(np.atleast_1d(omega).shape, complex) * ganho
    for linha in np.asarray(sos, float):
        h = h * resposta_z(linha[:3], linha[3:], omega)
    return h


def atraso_grupo_z(zeros, polos, omega) -> np.ndarray:
    """tau(w) = -d arg H(e^jw)/dw, em amostras, de forma analítica.

    Com o mesmo número de polos e zeros (caso da bilinear), H(z) é um produto
    de fatores (1 - r z^-1). Para r = rho e^{j theta}, o fator contribui com
        (rho cos(w - theta) - rho^2) / (1 - 2 rho cos(w - theta) + rho^2),
    somado para polos (denominador) e subtraído para zeros (numerador).
    Conferência: um polo real rho = 0,9 dá tau(0) = rho/(1 - rho) = 9 amostras;
    um zero sobre o círculo (rho = 1) contribui com +1/2 amostra (ex.: 1 + z^-1),
    exceto no próprio zero, onde a fase salta pi.
    """
    zeros, polos = np.asarray(zeros, complex), np.asarray(polos, complex)
    if len(zeros) != len(polos):
        raise ValueError("Use o mesmo número de polos e zeros (complete com zeros em z = 0).")
    w = np.atleast_1d(np.asarray(omega, float))
    tau = np.zeros_like(w)
    for r, sinal in [(p, 1.0) for p in polos] + [(z, -1.0) for z in zeros]:
        rho, th = abs(r), np.angle(r)
        c = np.cos(w - th)
        tau += sinal * (rho * c - rho**2) / (1 - 2 * rho * c + rho**2)
    return tau


def frequencia_sem_predistorcao(f_analogica_hz, fs: float):
    """Onde uma borda analógica F aparece no digital sem pré-distorção:
    f = (fs/pi) arctan(pi F/fs) (sempre f < F)."""
    return fs / np.pi * np.arctan(np.pi * np.asarray(f_analogica_hz, float) / fs)
