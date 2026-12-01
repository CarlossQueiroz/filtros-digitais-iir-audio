"""Testes das métricas de avaliação com sinais sintéticos de resposta conhecida."""

import numpy as np
import pytest

from pds import metricas as mt

RNG = np.random.default_rng(31)
FS = 48000.0


def test_snr_mse_correlacao_conhecidos():
    ref = np.sin(2 * np.pi * 440 * np.arange(48000) / FS)          # potência 0,5
    ruido = RNG.normal(0, np.sqrt(0.005), ref.size)                 # potência 0,005 -> SNR 20 dB
    est = ref + ruido
    assert mt.snr_referencia(ref, est) == pytest.approx(20.0, abs=0.1)
    assert mt.mse(ref, est) == pytest.approx(0.005, rel=0.03)
    assert mt.correlacao(ref, est) == pytest.approx(np.sqrt(0.5 / 0.505), abs=1e-3)


def test_atraso_otimo_e_alinhamento():
    ref = RNG.normal(size=5000)
    est = np.concatenate([np.zeros(37), ref[:-37]])                 # est = ref atrasado de 37
    d = mt.atraso_otimo(ref, est, 100)
    assert d == 37
    a, b = mt.alinhar(ref, est, d)
    assert np.allclose(a, b)


def test_potencia_faixas_respeita_parseval():
    x = 0.3 * np.sin(2 * np.pi * 1000 * np.arange(48000) / FS) + 0.1 * np.sin(2 * np.pi * 5000 * np.arange(48000) / FS)
    p = mt.potencia_faixas(x, FS, [(0, 2000), (2000, 24001)])
    assert p[0] == pytest.approx(0.045, rel=1e-9) and p[1] == pytest.approx(0.005, rel=1e-9)


def test_piso_ruido_de_ruido_branco():
    sigma = 0.05
    x = RNG.normal(0, sigma, 2**19)
    f, piso = mt.piso_ruido_stft(x, FS)
    dep = sigma**2 / (FS / 2)
    # percentil 10 de uma variável qui-quadrado com 2 g.l. (escala média 1): -ln(0,9) = 0,105
    assert np.median(piso[10:-10]) == pytest.approx(dep * -np.log(0.9), rel=0.1)


def test_distancia_espectral_log():
    a = np.ones(100)
    assert mt.distancia_espectral_log(a, a) == 0.0
    assert mt.distancia_espectral_log(a, 10 * a) == pytest.approx(10.0)


def test_mse_previsto_casos_limite():
    s_r, s_v = np.ones(10), 2 * np.ones(10)
    assert mt.mse_previsto(s_r, s_v, np.ones(10), 1.0) == pytest.approx(20.0)   # passa tudo: fica todo o ruído
    assert mt.mse_previsto(s_r, s_v, np.zeros(10), 1.0) == pytest.approx(10.0)  # corta tudo: perde toda a música


def test_banda_ideal_otima_escolhe_onde_a_musica_domina():
    f = np.arange(0, 1000.0)
    s_r = np.where((f >= 100) & (f < 300), 10.0, 0.0)               # música só em [100, 300)
    s_v = np.ones_like(f)                                           # ruído branco
    f1, f2, m, _ = mt.banda_ideal_otima(f, s_r, s_v, np.arange(0, 400, 10.0), np.arange(200, 900, 10.0))
    assert (f1, f2) == (100.0, 300.0)
    assert m == pytest.approx(200.0)                                # ruído dentro da banda
