"""Testes das estruturas Forma Direta I e II e da cascata."""

import numpy as np
import pytest
from scipy import signal

from pds import analogico as an, discretizacao as dz, equacao_diferencas as ed, estruturas as es

FS = 48000.0
RNG = np.random.default_rng(23)


def _sos(tipo="passa-baixas", fp=885.0, fst=1148.4, a_s=55.0):
    if tipo == "passa-altas":
        fp, fst = fst, fp
    z, p, k = an.projetar(tipo, "chebyshev2", fp, fst, 1.0, a_s)["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    secoes, g = an.normalizar_secoes(secoes, kk, tipo)
    return dz.cascata_bilinear(secoes, g, FS)


@pytest.mark.parametrize("estrutura", ["FD-I", "FD-II"])
@pytest.mark.parametrize("b,a", [([0.5, 0.5], [1.0]),                      # FIR
                                 ([1.0], [1.0, -0.5]),                     # só polos
                                 ([0.2, 0.3, 0.1], [1.0, -0.4]),           # M > N
                                 ([0.3], [1.0, -1.2, 0.5]),                # N > M
                                 ([0.1, 0.2, 0.1], [1.0, -1.1, 0.3])])     # biquad
def test_estruturas_iguais_a_lfilter_em_sistemas_simples(estrutura, b, a):
    x = RNG.normal(size=500)
    assert np.allclose(es.ESTRUTURAS[estrutura](b, a, x), signal.lfilter(b, a, x), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("tipo", ["passa-baixas", "passa-altas"])
@pytest.mark.parametrize("estrutura", ["FD-I", "FD-II"])
def test_cascata_igual_a_sosfilt(tipo, estrutura):
    sos, g = _sos(tipo)
    x = RNG.normal(size=4000)
    assert np.allclose(es.cascata(sos, g, x, estrutura), g * signal.sosfilt(sos, x), rtol=1e-10, atol=1e-13)


def test_fdi_e_fdii_iguais_a_equacao_de_diferencas_em_filtro_bem_condicionado():
    sos, g = _sos(fp=6000.0, fst=12000.0, a_s=30.0)
    b, a = dz.sos_para_polinomios(sos, g)
    x = RNG.normal(size=2000)
    ref = ed.equacao_diferencas(b, a, x)
    assert np.allclose(es.forma_direta_1(b, a, x), ref, rtol=1e-10, atol=1e-13)
    assert np.allclose(es.forma_direta_2(b, a, x), ref, rtol=1e-10, atol=1e-13)


def test_contagem_de_operacoes_biquad():
    c1 = es.contagem_operacoes([0.2, 0.3, 0.2], [1.0, -1.1, 0.3], "FD-I")
    c2 = es.contagem_operacoes([0.2, 0.3, 0.2], [1.0, -1.1, 0.3], "FD-II")
    assert c1 == {"multiplicacoes": 5, "somas": 4, "registradores": 4, "coeficientes": 5}
    assert c2["registradores"] == 2 and c2["multiplicacoes"] == 5


def test_contagem_cascata_soma_secoes_e_ganho():
    sos = np.array([[0.2, 0.3, 0.2, 1.0, -1.1, 0.3], [0.1, 0.1, 0.0, 1.0, -0.8, 0.0]])
    c = es.contagem_cascata(sos, 2.0, "FD-II")
    assert c == {"multiplicacoes": 5 + 3 + 1, "somas": 4 + 2, "registradores": 2 + 1, "coeficientes": 9}


def test_ganho_no_interno():
    # A(z) = 1 - 0,5 z^-1: max |1/A| = 1/(1 - 0,5) = 2 (em w = 0)
    assert es.ganho_maximo_no_interno([1.0, -0.5]) == pytest.approx(2.0)


def test_exige_a0_unitario():
    with pytest.raises(ValueError):
        es.forma_direta_2([1.0], [0.5, 0.1], np.ones(3))
