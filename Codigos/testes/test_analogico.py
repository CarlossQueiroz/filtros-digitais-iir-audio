"""Testes do projeto analógico: implementação manual x referência scipy.signal.

As funções de scipy servem apenas de conferência (PLANEJAMENTO_FASE0.md, Seção 2.3).
"""

import numpy as np
import pytest
from scipy import signal

from pds import analogico as an

# Especificações de teste variadas (Ap, As, razão)
CASOS_ORDEM = [(1.0, 40.0, 1.5), (0.5, 60.0, 1.2), (3.0, 20.0, 2.0), (1.0, 55.84, 1.3253), (0.1, 80.0, 1.05)]


@pytest.mark.parametrize("a_p,a_s,r", CASOS_ORDEM)
def test_ordens_iguais_as_de_referencia(a_p, a_s, r):
    wp, ws = 1.0, r
    assert an.ordem_butterworth(a_p, a_s, r)[1] == signal.buttord(wp, ws, a_p, a_s, analog=True)[0]
    assert an.ordem_chebyshev(a_p, a_s, r)[1] == signal.cheb1ord(wp, ws, a_p, a_s, analog=True)[0]
    assert an.ordem_chebyshev(a_p, a_s, r)[1] == signal.cheb2ord(wp, ws, a_p, a_s, analog=True)[0]
    assert an.ordem_eliptica(a_p, a_s, r)[1] == signal.ellipord(wp, ws, a_p, a_s, analog=True)[0]


def _mesmas_raizes(a, b, tol=1e-9):
    # Emparelhamento pela raiz mais próxima (a ordenação de pares conjugados
    # é instável quando a parte imaginária residual é ~1e-16).
    a, b = list(np.asarray(a, complex)), list(np.asarray(b, complex))
    assert len(a) == len(b)
    for r in a:
        i = int(np.argmin([abs(r - q) for q in b]))
        assert abs(r - b[i]) <= tol * max(1.0, abs(r))
        b.pop(i)


@pytest.mark.parametrize("n", [1, 2, 5, 10, 11])
def test_prototipos_iguais_aos_de_referencia(n):
    z, p, k = an.prototipo_butterworth(n)
    zr, pr, kr = signal.buttap(n)
    _mesmas_raizes(p, pr)
    assert k == pytest.approx(kr)
    z, p, k = an.prototipo_chebyshev1(n, 1.0)
    zr, pr, kr = signal.cheb1ap(n, 1.0)
    _mesmas_raizes(p, pr)
    assert k == pytest.approx(kr)
    z, p, k = an.prototipo_chebyshev2(n, 55.0)
    zr, pr, kr = signal.cheb2ap(n, 55.0)
    _mesmas_raizes(p, pr)
    _mesmas_raizes(z, zr)
    assert k == pytest.approx(kr)


@pytest.mark.parametrize("ap", ["butterworth", "chebyshev1", "chebyshev2"])
def test_transformacoes_iguais_as_de_referencia(ap):
    z0, p0, k0 = an.prototipo(ap, 7, 1.0, 50.0)
    w0 = 2 * np.pi * 1000.0
    z, p, k = an.pb_para_pb(z0, p0, k0, w0)
    zr, pr, kr = signal.lp2lp_zpk(z0, p0, k0, w0)
    _mesmas_raizes(z, zr, 1e-6)
    _mesmas_raizes(p, pr, 1e-6)
    assert k == pytest.approx(kr, rel=1e-9)
    z, p, k = an.pb_para_pa(z0, p0, k0, w0)
    zr, pr, kr = signal.lp2hp_zpk(z0, p0, k0, w0)
    _mesmas_raizes(z, zr, 1e-6)
    _mesmas_raizes(p, pr, 1e-6)
    assert k == pytest.approx(kr, rel=1e-9)


def test_resposta_em_frequencia_igual_a_freqs_zpk():
    z, p, k = an.pb_para_pa(*an.prototipo_chebyshev2(9, 60.0), 2 * np.pi * 900)
    w = np.logspace(1, 6, 500)
    _, h_ref = signal.freqs_zpk(z, p, k, worN=w)
    assert np.allclose(an.resposta_frequencia(z, p, k, w), h_ref, rtol=1e-9, atol=1e-15)


def test_atraso_de_grupo_analitico_igual_a_derivada_numerica():
    z, p, k = an.pb_para_pb(*an.prototipo_chebyshev2(8, 50.0), 2 * np.pi * 1000)
    w = np.linspace(2 * np.pi * 10, 2 * np.pi * 800, 4000)  # banda passante, longe dos zeros
    fase = np.unwrap(np.angle(an.resposta_frequencia(z, p, k, w)))
    tau_num = -np.gradient(fase, w)
    tau = an.atraso_grupo(z, p, k, w)
    assert np.allclose(tau[5:-5], tau_num[5:-5], rtol=1e-4)


def test_atraso_de_grupo_polo_real_simples():
    # H(s) = 1/(s + a): tau(W) = a/(a^2 + W^2); tau(0) = 1/a
    a = 100.0
    assert an.atraso_grupo([], [-a], a, [0.0])[0] == pytest.approx(1 / a)


@pytest.mark.parametrize("tipo,ap", [("passa-baixas", "chebyshev2"), ("passa-altas", "chebyshev2"),
                                     ("passa-altas", "butterworth"), ("passa-baixas", "chebyshev1")])
def test_secoes_reproduzem_a_resposta(tipo, ap):
    fp, fst = (900.0, 1200.0) if tipo == "passa-baixas" else (1200.0, 900.0)
    proj = an.projetar(tipo, ap, fp, fst, 1.0, 50.0)
    z, p, k = proj["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    assert sum(2 if s["den"][0] else 1 for s in secoes) == len(p)
    w = 2 * np.pi * np.logspace(1, np.log10(24000), 800)
    assert np.allclose(an.resposta_secoes(secoes, kk, w), an.resposta_frequencia(z, p, k, w), rtol=1e-7)


@pytest.mark.parametrize("tipo", ["passa-baixas", "passa-altas"])
def test_secoes_normalizadas_tem_ganho_unitario_e_mesma_resposta(tipo):
    fp, fst = (880.0, 1170.0) if tipo == "passa-baixas" else (1170.0, 880.0)
    z, p, k = an.projetar(tipo, "chebyshev2", fp, fst, 1.0, 55.0)["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    norm, residual = an.normalizar_secoes(secoes, kk, tipo)
    assert residual == pytest.approx(1.0, rel=1e-9)  # Chebyshev II: ganho 1 na banda passante
    w_ref = 1e-3 if tipo == "passa-baixas" else 1e9
    for sec in norm:
        assert abs(an.resposta_secoes([sec], 1.0, [w_ref])[0]) == pytest.approx(1.0, rel=1e-6)
    w = 2 * np.pi * np.logspace(1, 4.3, 300)
    assert np.allclose(an.resposta_secoes(norm, residual, w), an.resposta_frequencia(z, p, k, w), rtol=1e-7)


def test_polinomios_reproduzem_a_resposta():
    z, p, k = an.projetar("passa-baixas", "chebyshev2", 900, 1200, 1, 50)["zpk"]
    b, a = an.zpk_para_polinomios(z, p, k)
    w = 2 * np.pi * np.linspace(10, 3000, 300)
    h = np.polyval(b, 1j * w) / np.polyval(a, 1j * w)
    assert np.allclose(h, an.resposta_frequencia(z, p, k, w), rtol=1e-6)


@pytest.mark.parametrize("ap", ["butterworth", "chebyshev1", "chebyshev2"])
@pytest.mark.parametrize("tipo", ["passa-baixas", "passa-altas"])
def test_projeto_atende_a_mascara_com_igualdade_na_borda_esperada(tipo, ap):
    fp, fst = (880.0, 1170.0) if tipo == "passa-baixas" else (1170.0, 880.0)
    a_p, a_s = 1.0, 55.0
    proj = an.projetar(tipo, ap, fp, fst, a_p, a_s)
    v = an.verificar_mascara(*proj["zpk"], tipo, fp, fst, a_p, a_s, f_max=24000)
    assert v["atende"]
    if ap == "chebyshev2":
        assert v["a_fst_db"] == pytest.approx(a_s, abs=1e-6)  # igualdade na rejeição
    else:
        assert v["a_fp_db"] == pytest.approx(a_p, abs=1e-6)   # igualdade na passante


def test_ordem_insuficiente_nao_atende():
    proj = an.projetar("passa-baixas", "chebyshev2", 880, 1170, 1.0, 55.0)
    menor = an.projetar("passa-baixas", "chebyshev2", 880, 1170, 1.0, 55.0, n=proj["n"] - 1)
    assert not an.verificar_mascara(*menor["zpk"], "passa-baixas", 880, 1170, 1.0, 55.0, 24000)["atende"]


def test_projeto_igual_ao_de_referencia_scipy():
    # Mesma ordem e mesma W0 -> mesmo filtro que scipy.signal.cheby2(analog=True)
    proj = an.projetar("passa-altas", "chebyshev2", 1170, 880, 1.0, 60.0)
    zr, pr, kr = signal.cheby2(proj["n"], 60.0, proj["w0_rad_s"], "highpass", analog=True, output="zpk")
    w = 2 * np.pi * np.logspace(1, 4.4, 400)
    assert np.allclose(an.resposta_frequencia(*proj["zpk"], w), signal.freqs_zpk(zr, pr, kr, w)[1], rtol=1e-8)


def test_frequencia_predistorcida():
    fs = 48000.0
    assert an.frequencia_predistorcida(12000.0, fs) == pytest.approx(fs / np.pi)  # tan(pi/4) = 1
    assert an.frequencia_predistorcida(10.0, fs) == pytest.approx(10.0, rel=1e-6)  # f << fs
    with pytest.raises(ValueError):
        an.frequencia_predistorcida(24000.0, fs)


def test_razao_incoerente_gera_erro():
    with pytest.raises(ValueError):
        an.razao_seletividade("passa-baixas", 1200.0, 900.0)
