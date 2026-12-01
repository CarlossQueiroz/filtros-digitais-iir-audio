"""Diagramas de blocos das estruturas digitais (Fase 4c; item O7).

Desenhados com primitivas do matplotlib (sem dependências extras), na
notação usual de livros-texto de PDS:
  * somador: círculo com "+";
  * atraso unitário: caixa "z^-1";
  * multiplicador: seta rotulada com o coeficiente (ganho do ramo);
  * nó de derivação: ponto cheio.

Os mesmos desenhos servem para rótulos simbólicos (b_k, -a_k) e numéricos
(coeficientes reais com vírgula decimal). Os coeficientes dos ramos de
realimentação são rotulados com -a_k, que é o ganho efetivamente aplicado
ao sinal (y[n] = ... - a_k y[n-k]).
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

R_SOM = 0.14          # raio do somador
L_ATR, A_ATR = 0.42, 0.30  # largura e altura da caixa de atraso
FONTE = 6.5


def _seta(ax, p0, p1, alvo_raio=0.0, origem_raio=0.0, rotulo=None, deslocamento=0.11, fonte=FONTE):
    """Seta de p0 a p1, recuada do raio do somador de destino/origem."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    u = d / np.linalg.norm(d)
    a, b = p0 + u * origem_raio, p1 - u * alvo_raio
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, lw=0.6, color="black",
                                 shrinkA=0, shrinkB=0))
    if rotulo:
        meio = (a + b) / 2
        normal = np.array([-u[1], u[0]])
        if normal[1] < 0 or (abs(normal[1]) < 1e-9 and normal[0] > 0):
            normal = -normal
        pos = meio + normal * deslocamento
        ax.text(*pos, rotulo, ha="center", va="bottom" if abs(u[0]) > 0.5 else "center", fontsize=fonte)


def _linha(ax, pts, estilo="-"):
    pts = np.array(pts, float)
    ax.plot(pts[:, 0], pts[:, 1], color="black", lw=0.6, ls=estilo, solid_capstyle="butt")


def _somador(ax, c):
    ax.add_patch(Circle(c, R_SOM, fill=False, lw=0.6))
    ax.text(c[0], c[1], "+", ha="center", va="center", fontsize=FONTE + 1)


def _no(ax, c):
    ax.add_patch(Circle(c, 0.035, color="black"))


def _atraso_vertical(ax, x, y_sup, y_inf, tracejado=False):
    """Linha do nó superior até a caixa z^-1 e seta da caixa ao nó inferior."""
    yc = (y_sup + y_inf) / 2
    if tracejado:
        _linha(ax, [(x, y_sup), (x, y_inf)], ":")
        ax.text(x + 0.12, yc, r"$\vdots$", ha="left", va="center", fontsize=FONTE + 2)
        return
    _linha(ax, [(x, y_sup), (x, yc + A_ATR / 2)])
    ax.add_patch(Rectangle((x - L_ATR / 2, yc - A_ATR / 2), L_ATR, A_ATR, fill=False, lw=0.6))
    ax.text(x, yc, "$z^{-1}$", ha="center", va="center", fontsize=FONTE)
    _seta(ax, (x, yc - A_ATR / 2), (x, y_inf))


def _linhas_y(n_linhas, reticencias):
    """Ordenadas das linhas (0, -1, ..., com um degrau extra antes da última se houver '⋮')."""
    ys = [-float(i) for i in range(n_linhas)]
    if reticencias and n_linhas >= 3:
        ys[-1] -= 1.0
    return ys


def diagrama_fd1(ax, rot_b, rot_a, reticencias=False, entrada="x[n]", saida="y[n]", ramo=1.4):
    """Forma Direta I: zeros (esquerda) seguidos de polos (direita).

    rot_b: rótulos de b_0..b_M; rot_a: rótulos de -a_1..-a_N (M = N).
    """
    n = len(rot_b)
    ys = _linhas_y(n, reticencias)
    X = 0.9
    SB = X + ramo
    SA = SB + 0.9
    Y = SA + ramo
    ax.text(-0.15, 0, f"${entrada}$", ha="right", va="center", fontsize=FONTE + 0.5)
    _linha(ax, [(0, 0), (X, 0)])
    _no(ax, (X, 0))
    for i, y in enumerate(ys):
        ultimo = i == n - 1
        if i > 0:
            _atraso_vertical(ax, X, ys[i - 1], y, tracejado=reticencias and ultimo)
            _atraso_vertical(ax, Y, ys[i - 1], y, tracejado=reticencias and ultimo)
            _no(ax, (X, y))
            _no(ax, (Y, y))
        if not ultimo:
            _somador(ax, (SB, y))
            _seta(ax, (X, y), (SB, y), alvo_raio=R_SOM, rotulo=rot_b[i])
            if i > 0:
                _somador(ax, (SA, y))
                _seta(ax, (Y, y), (SA, y), alvo_raio=R_SOM, rotulo=rot_a[i - 1])
        else:   # última linha: sem somador; o ramo sobe até o somador de cima
            _linha(ax, [(X, y), (SB, y)])
            ax.text((X + SB) / 2, y + 0.11, rot_b[i], ha="center", va="bottom", fontsize=FONTE)
            _linha(ax, [(Y, y), (SA, y)])
            ax.text((Y + SA) / 2, y + 0.11, rot_a[i - 1], ha="center", va="bottom", fontsize=FONTE)
            _seta(ax, (SB, y), (SB, ys[i - 1]), alvo_raio=R_SOM)
            _seta(ax, (SA, y), (SA, ys[i - 1]), alvo_raio=R_SOM)
        if 0 < i < n - 1:
            _seta(ax, (SB, y), (SB, ys[i - 1]), alvo_raio=R_SOM, origem_raio=R_SOM)
            _seta(ax, (SA, y), (SA, ys[i - 1]), alvo_raio=R_SOM, origem_raio=R_SOM)
    # linha de cima: somador dos zeros -> somador dos polos -> nó de saída
    _seta(ax, (SB, 0), (SA, 0), alvo_raio=R_SOM, origem_raio=R_SOM)
    _somador(ax, (SA, 0))
    _linha(ax, [(SA + R_SOM, 0), (Y, 0)])
    _no(ax, (Y, 0))
    _seta(ax, (Y, 0), (Y + 0.7, 0))
    ax.text(Y + 0.78, 0, f"${saida}$", ha="left", va="center", fontsize=FONTE + 0.5)
    _enquadrar(ax, -0.9, Y + 1.4, ys[-1] - 0.35, 0.45)


def diagrama_fd2(ax, rot_b, rot_a, reticencias=False, entrada="x[n]", saida="y[n]", ramo=1.4):
    """Forma Direta II (canônica): polos (esquerda) e zeros (direita) sobre
    uma única linha de atraso w[n]."""
    n = len(rot_b)
    ys = _linhas_y(n, reticencias)
    SA = 1.0
    W = SA + ramo
    SB = W + ramo
    ax.text(-0.15, 0, f"${entrada}$", ha="right", va="center", fontsize=FONTE + 0.5)
    _seta(ax, (0, 0), (SA, 0), alvo_raio=R_SOM)
    _somador(ax, (SA, 0))
    _linha(ax, [(SA + R_SOM, 0), (W, 0)])
    _no(ax, (W, 0))
    ax.text((SA + W) / 2, 0.11, "$w[n]$", ha="center", va="bottom", fontsize=FONTE - 0.5)
    _seta(ax, (W, 0), (SB, 0), alvo_raio=R_SOM, rotulo=rot_b[0])
    _somador(ax, (SB, 0))
    _seta(ax, (SB, 0), (SB + 0.8, 0), origem_raio=R_SOM)
    ax.text(SB + 0.88, 0, f"${saida}$", ha="left", va="center", fontsize=FONTE + 0.5)
    for i in range(1, n):
        y, ultimo = ys[i], i == n - 1
        _atraso_vertical(ax, W, ys[i - 1], y, tracejado=reticencias and ultimo)
        _no(ax, (W, y))
        if not ultimo:
            _somador(ax, (SA, y))
            _somador(ax, (SB, y))
            _seta(ax, (W, y), (SA, y), alvo_raio=R_SOM, rotulo=rot_a[i - 1])
            _seta(ax, (W, y), (SB, y), alvo_raio=R_SOM, rotulo=rot_b[i])
            _seta(ax, (SA, y), (SA, ys[i - 1]), alvo_raio=R_SOM, origem_raio=R_SOM)
            _seta(ax, (SB, y), (SB, ys[i - 1]), alvo_raio=R_SOM, origem_raio=R_SOM)
        else:
            _linha(ax, [(W, y), (SA, y)])
            ax.text((W + SA) / 2, y + 0.11, rot_a[i - 1], ha="center", va="bottom", fontsize=FONTE)
            _linha(ax, [(W, y), (SB, y)])
            ax.text((W + SB) / 2, y + 0.11, rot_b[i], ha="center", va="bottom", fontsize=FONTE)
            _seta(ax, (SA, y), (SA, ys[i - 1]), alvo_raio=R_SOM)
            _seta(ax, (SB, y), (SB, ys[i - 1]), alvo_raio=R_SOM)
    _enquadrar(ax, -0.9, SB + 1.5, ys[-1] - 0.35, 0.45)


def diagrama_cascata(ax, rotulos_secoes, ganho_rotulo=None):
    """Cascata: x[n] -> [H_1] -> ... -> [H_L] (-> x g) -> y[n]."""
    larg, alt, passo = 0.95, 0.62, 1.35
    x0 = 0.6
    ax.text(-0.1, 0, "$x[n]$", ha="right", va="center", fontsize=FONTE + 0.5)
    pos = 0.0
    for i, rot in enumerate(rotulos_secoes):
        xc = x0 + i * passo + larg / 2
        _seta(ax, (pos, 0), (xc - larg / 2, 0))
        ax.add_patch(Rectangle((xc - larg / 2, -alt / 2), larg, alt, fill=False, lw=0.6))
        ax.text(xc, 0, rot, ha="center", va="center", fontsize=FONTE)
        pos = xc + larg / 2
    if ganho_rotulo:
        _seta(ax, (pos, 0), (pos + 0.9, 0), rotulo=ganho_rotulo)
        pos += 0.9
    _seta(ax, (pos, 0), (pos + 0.6, 0))
    ax.text(pos + 0.68, 0, "$y[n]$", ha="left", va="center", fontsize=FONTE + 0.5)
    _enquadrar(ax, -0.9, pos + 1.4, -0.5, 0.5)


def _enquadrar(ax, x0, x1, y0, y1):
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.axis("off")


def rotulo_numerico(v: float, casas: int = 6) -> str:
    """Coeficiente com vírgula decimal e sinal tipográfico de menos."""
    return f"{v:.{casas}f}".replace(".", ",").replace("-", "−")
