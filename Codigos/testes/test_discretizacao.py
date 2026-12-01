"""Testes da discretização bilinear: dedução simbólica, fórmulas fechadas e referência scipy."""

import numpy as np
import pytest
import sympy as sp
from scipy import signal

from pds import analogico as an, discretizacao as dz

FS = 48000.0
RNG = np.random.default_rng(7)


@pytest.fixture(scope="module")
def deducao():
    return dz.deducao_simbolica()


def test_expressoes_simbolicas_iguais_as_formulas_fechadas(deducao):
    sim = deducao["simbolos"]
    B0, B1, B2 = sim["B"]
    A0, A1, A2 = sim["A"]
    for _ in range(5):
        num = RNG.uniform(0.1, 3, 3) * [1, 1e3, 1e7]
        den = RNG.uniform(0.1, 3, 3) * [1, 1e3, 1e7]
        val = {sim["K"]: 2 * FS, B2: num[0], B1: num[1], B0: num[2], A2: den[0], A1: den[1], A0: den[2]}
        b, a = dz.bilinear_secao(num, den, FS)
        for i in range(3):
            assert float(deducao["segunda_ordem"][f"b{i}"].subs(val)) == pytest.approx(b[i], rel=1e-12)
        for i in (1, 2):
            assert float(deducao["segunda_ordem"][f"a{i}"].subs(val)) == pytest.approx(a[i], rel=1e-12)


def test_expressoes_simbolicas_primeira_ordem(deducao):
    sim = deducao["simbolos"]
    B0, B1, _ = sim["B"]
    A0, A1, _ = sim["A"]
    num, den = [0.0, 1.0, 0.0], [0.0, 1.0, 5000.0]
    val = {sim["K"]: 2 * FS, B1: 1.0, B0: 0.0, A1: 1.0, A0: 5000.0}
    b, a = dz.bilinear_secao(num, den, FS)
    assert float(deducao["primeira_ordem"]["b0"].subs(val)) == pytest.approx(b[0])
    assert float(deducao["primeira_ordem"]["b1"].subs(val)) == pytest.approx(b[1])
    assert float(deducao["primeira_ordem"]["a1"].subs(val)) == pytest.approx(a[1])


def test_mapeamento_e_estabilidade_simbolicos(deducao):
    sim = deducao["simbolos"]
    alvo = sp.I * sim["K"] * sp.tan(sim["omega"] / 2)
    assert sp.simplify(deducao["s_circulo"] - alvo) == 0
    # |z|^2 - 1 tem o sinal de 4 K sigma: estável (sigma < 0) <=> |z| < 1
    assert sp.simplify(deducao["estabilidade_diferenca"] - 4 * sim["K"] * sim["sigma"]) == 0


@pytest.mark.parametrize("num,den", [([1.0, 0.0, 3.4e7], [1.0, 973.3, 3.55e7]),
                                     ([0.67, 0.0, 3.55e7], [1.0, 973.3, 3.55e7]),
                                     ([1.0, 0.0, 5.3e5], [1.0, 7452.3, 1.47e7])])
def test_secao_segunda_ordem_igual_a_scipy_bilinear(num, den):
    b, a = dz.bilinear_secao(num, den, FS)
    br, ar = signal.bilinear(num, den, FS)
    assert np.allclose(b, br, rtol=1e-12, atol=1e-15)
    assert np.allclose(a, ar, rtol=1e-12, atol=1e-15)


def test_secao_primeira_ordem_igual_a_scipy_bilinear():
    b, a = dz.bilinear_secao([0.0, 0.0, 10382.9], [0.0, 1.0, 10382.9], FS)
    br, ar = signal.bilinear([10382.9], [1.0, 10382.9], FS)
    assert np.allclose(b, br, rtol=1e-12) and np.allclose(a, ar, rtol=1e-12)
    assert len(a) == 2  # sem polo redundante em z = -1


def _filtro(tipo):
    fp, fst = (885.0, 1148.4) if tipo == "passa-baixas" else (1148.4, 885.0)
    return an.projetar(tipo, "chebyshev2", fp, fst, 1.0, 58.0)


@pytest.mark.parametrize("tipo", ["passa-baixas", "passa-altas"])
def test_bilinear_zpk_igual_a_scipy(tipo):
    z, p, k = _filtro(tipo)["zpk"]
    zd, pd, kd = dz.bilinear_zpk(z, p, k, FS)
    zr, pr, kr = signal.bilinear_zpk(z, p, k, FS)
    for mine, ref in ((zd, zr), (pd, pr)):
        ref = list(ref)
        for r in mine:
            i = int(np.argmin(np.abs(np.array(ref) - r)))
            assert abs(r - ref[i]) < 1e-10
            ref.pop(i)
    assert kd == pytest.approx(kr, rel=1e-10)


@pytest.mark.parametrize("tipo", ["passa-baixas", "passa-altas"])
def test_cascata_zpk_e_analogico_coincidem_no_eixo_deformado(tipo):
    proj = _filtro(tipo)
    z, p, k = proj["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    secoes, g = an.normalizar_secoes(secoes, kk, tipo)
    sos, g = dz.cascata_bilinear(secoes, g, FS)
    omega = np.linspace(1e-4, np.pi - 1e-4, 3000)
    h_sos = dz.resposta_sos(sos, g, omega)
    zd, pd, kd = dz.bilinear_zpk(z, p, k, FS)
    h_zpk = signal.freqz_zpk(zd, pd, kd, worN=omega)[1]
    h_ana = an.resposta_frequencia(z, p, k, 2 * FS * np.tan(omega / 2))  # Omega = K tan(w/2)
    assert np.allclose(h_sos, h_zpk, rtol=1e-8, atol=1e-12)
    assert np.allclose(h_sos, h_ana, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("tipo", ["passa-baixas", "passa-altas"])
def test_polos_dentro_do_circulo_e_zeros_sobre_ele(tipo):
    z, p, k = _filtro(tipo)["zpk"]
    zd, pd, _ = dz.bilinear_zpk(z, p, k, FS)
    assert np.all(np.abs(pd) < 1)
    assert np.allclose(np.abs(zd), 1.0, atol=1e-12)  # zeros de Chebyshev II no eixo jW -> |z| = 1


def test_ganho_preservado_em_dc_e_nyquist():
    for tipo, omega in (("passa-baixas", 0.0), ("passa-altas", np.pi)):
        z, p, k = _filtro(tipo)["zpk"]
        secoes, kk = an.secoes_segunda_ordem(z, p, k)
        secoes, g = an.normalizar_secoes(secoes, kk, tipo)
        sos, g = dz.cascata_bilinear(secoes, g, FS)
        for linha in sos:
            assert abs(dz.resposta_z(linha[:3], linha[3:], [omega])[0]) == pytest.approx(1.0, rel=1e-9)


def test_polinomios_expandidos_reproduzem_a_cascata():
    # Filtro BEM CONDICIONADO (ordem baixa, bordas longe de z = 1) para testar
    # só a álgebra da expansão. Nos filtros reais (ordem 11-12, polos perto de
    # z = 1) a forma expandida perde precisão: isso é medido no script da
    # etapa como evidência para o critério C1 (cascata), não aqui.
    proj = an.projetar("passa-baixas", "chebyshev2", 6000.0, 12000.0, 1.0, 30.0)
    z, p, k = proj["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    secoes, g = an.normalizar_secoes(secoes, kk, "passa-baixas")
    sos, g = dz.cascata_bilinear(secoes, g, FS)
    b, a = dz.sos_para_polinomios(sos, g)
    assert len(a) - 1 == len(p)  # grau = ordem do filtro
    omega = np.linspace(0.001, np.pi - 0.001, 500)
    assert np.allclose(dz.resposta_z(b, a, omega), dz.resposta_sos(sos, g, omega), rtol=1e-10, atol=1e-13)


def test_raizes_sos_iguais_ao_mapeamento_zpk():
    z, p, k = _filtro("passa-altas")["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    secoes, g = an.normalizar_secoes(secoes, kk, "passa-altas")
    sos, _ = dz.cascata_bilinear(secoes, g, FS)
    _, polos = dz.raizes_sos(sos)
    _, pd, _ = dz.bilinear_zpk(z, p, k, FS)
    assert np.allclose(np.sort_complex(polos), np.sort_complex(pd), atol=1e-10)


def test_frequencia_sem_predistorcao_inverte_a_predistorcao():
    f = np.array([100.0, 884.03, 1146.24, 10000.0])
    assert np.allclose(dz.frequencia_sem_predistorcao(an.frequencia_predistorcida(f, FS), FS), f)
    assert np.all(dz.frequencia_sem_predistorcao(f, FS) < f)


def test_atraso_grupo_z_casos_conhecidos():
    assert dz.atraso_grupo_z([0.0], [0.9], [0.0])[0] == pytest.approx(9.0)      # 1/(1 - 0,9 z^-1)
    assert dz.atraso_grupo_z([-1.0], [0.0], [0.3])[0] == pytest.approx(0.5)     # 1 + z^-1


@pytest.mark.parametrize("tipo", ["passa-baixas", "passa-altas"])
def test_atraso_grupo_z_igual_a_derivada_numerica_da_cascata(tipo):
    # Referência: derivada central da fase da CASCATA. (scipy.signal.group_delay
    # só aceita o polinômio expandido, que é numericamente frágil neste filtro;
    # ver Fase 4b.)
    proj = _filtro(tipo)
    z, p, k = proj["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    secoes, g = an.normalizar_secoes(secoes, kk, tipo)
    sos, g = dz.cascata_bilinear(secoes, g, FS)
    zd, pd, _ = dz.bilinear_zpk(z, p, k, FS)
    omega = np.linspace(0.01, 0.5, 400)
    no_circulo = np.abs(np.angle(zd[np.abs(np.abs(zd) - 1) < 1e-9]))
    longe = np.all(np.abs(omega[:, None] - no_circulo[None, :]) > 0.01, axis=1)
    om, h = omega[longe], 1e-6
    tau_num = -np.angle(dz.resposta_sos(sos, g, om + h) / dz.resposta_sos(sos, g, om - h)) / (2 * h)
    assert np.allclose(dz.atraso_grupo_z(zd, pd, om), tau_num, rtol=1e-5, atol=1e-5)
