"""Testes das equações de diferenças contra lfilter/sosfilt e propriedades conhecidas."""

import numpy as np
import pytest
from scipy import signal

from pds import analogico as an, discretizacao as dz, equacao_diferencas as ed

FS = 48000.0
RNG = np.random.default_rng(11)


def _sos(tipo="passa-baixas"):
    fp, fst = (885.0, 1148.4) if tipo == "passa-baixas" else (1148.4, 885.0)
    z, p, k = an.projetar(tipo, "chebyshev2", fp, fst, 1.0, 55.0)["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    secoes, g = an.normalizar_secoes(secoes, kk, tipo)
    return dz.cascata_bilinear(secoes, g, FS)


def test_media_movel_e_recursao_simples_conhecidas():
    # y[n] = (x[n] + x[n-1])/2  ->  impulso: [0,5; 0,5; 0; ...]
    assert np.allclose(ed.equacao_diferencas([0.5, 0.5], [1.0], ed.impulso(4)), [0.5, 0.5, 0, 0])
    # y[n] = x[n] + 0,5 y[n-1]  ->  h[n] = 0,5^n
    assert np.allclose(ed.equacao_diferencas([1.0], [1.0, -0.5], ed.impulso(6)), 0.5 ** np.arange(6))


def test_exige_a0_unitario():
    with pytest.raises(ValueError):
        ed.equacao_diferencas([1.0], [2.0, 0.1], np.ones(3))


def test_global_igual_a_lfilter_em_filtro_bem_condicionado():
    # Filtro de ordem baixa e polos longe de z = 1: testa só a implementação
    # do laço. Nos filtros reais (ordem 11-12), duas implementações da mesma
    # equação global divergem por arredondamento; isso é medido no script da
    # etapa como evidência para o critério C1, não aqui.
    z, p, k = an.projetar("passa-baixas", "chebyshev2", 6000.0, 12000.0, 1.0, 30.0)["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    secoes, g = an.normalizar_secoes(secoes, kk, "passa-baixas")
    sos, g = dz.cascata_bilinear(secoes, g, FS)
    b, a = dz.sos_para_polinomios(sos, g)
    x = RNG.normal(size=3000)
    assert np.allclose(ed.equacao_diferencas(b, a, x), signal.lfilter(b, a, x), rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("tipo", ["passa-baixas", "passa-altas"])
def test_secoes_iguais_a_sosfilt(tipo):
    sos, g = _sos(tipo)
    x = RNG.normal(size=3000)
    assert np.allclose(ed.equacao_diferencas_secoes(sos, g, x), g * signal.sosfilt(sos, x), rtol=1e-10, atol=1e-13)


def test_dft_da_resposta_ao_impulso_igual_a_hz():
    sos, g = _sos("passa-baixas")
    n = 8192
    h = ed.equacao_diferencas_secoes(sos, g, ed.impulso(n))
    omega = 2 * np.pi * np.arange(n // 2 + 1) / n
    assert np.allclose(np.fft.rfft(h), dz.resposta_sos(sos, g, omega), atol=1e-10)


def test_ganho_e_fase_em_regime_de_senoide():
    sos, g = _sos("passa-baixas")
    f = 329.59
    n = np.arange(12000)
    x = np.cos(2 * np.pi * f * n / FS)
    y = ed.equacao_diferencas_secoes(sos, g, x)
    amp, fase = ed.amplitude_fase_senoide(y, f, FS, inicio=6000)
    h = dz.resposta_sos(sos, g, [2 * np.pi * f / FS])[0]
    assert amp == pytest.approx(abs(h), rel=1e-9)
    assert np.angle(np.exp(1j * (fase - np.angle(h)))) == pytest.approx(0.0, abs=1e-8)


def test_amplitude_fase_de_senoide_sintetica():
    n = np.arange(5000)
    y = 0.3 * np.cos(2 * np.pi * 1000 * n / FS + 0.7)
    amp, fase = ed.amplitude_fase_senoide(y, 1000, FS, inicio=0)
    assert amp == pytest.approx(0.3) and fase == pytest.approx(0.7)


def test_amostras_ate_decair():
    assert ed.amostras_ate_decair([0.5]) == int(np.ceil(np.log(1e-12) / np.log(0.5)))
    with pytest.raises(ValueError):
        ed.amostras_ate_decair([1.0])


def test_latex_da_secao_tem_os_termos_esperados():
    txt = ed.latex_equacao_secao([0.5, -1.0, 0.5, 1.0, -1.9, 0.95], 1)
    assert txt.startswith("y_{1}[n] = 0{,}500000")
    assert "+ 1{,}900000\\,y_{1}[n-1]" in txt and "- 0{,}950000\\,y_{1}[n-2]" in txt
