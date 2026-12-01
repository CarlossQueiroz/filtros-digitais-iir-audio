"""Testes da verificação de correspondência com um modelo sintético conhecido:
x2[n] = g x1[n - d] + v[n]."""

import numpy as np
import pytest

from pds import correspondencia as cor


@pytest.fixture
def modelo():
    rng = np.random.default_rng(7)
    fs, n = 8000, 8000 * 4
    t = np.arange(n) / fs
    # "música" sintética: soma de harmônicos com envoltória variável
    x1 = (0.4 * np.sin(2 * np.pi * 110 * t) + 0.2 * np.sin(2 * np.pi * 220 * t)) \
        * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t))
    g, d, sigma = 0.9, 37, 0.03
    v = rng.normal(0, sigma, n)
    x2 = np.zeros(n)
    x2[d:] = g * x1[: n - d]
    x2 += v
    return fs, x1, x2, g, d, v


def test_recupera_atraso_e_ganho(modelo):
    fs, x1, x2, g, d, v = modelo
    lags, rho = cor.correlacao_normalizada(x2, x1)
    p = cor.pico_correlacao(lags, rho, exclusao=fs // 200)
    assert p["atraso_amostras"] == d
    a, b = cor.alinhar(x2, x1, d)
    assert cor.ganho_minimos_quadrados(b, a) == pytest.approx(g, rel=0.01)


def test_residuo_estima_o_ruido(modelo):
    fs, x1, x2, g, d, v = modelo
    a, b = cor.alinhar(x2, x1, d)
    r = cor.residuo(b, a, cor.ganho_minimos_quadrados(b, a))
    assert np.std(r) == pytest.approx(np.std(v), rel=0.02)
    c = cor.coerencia_media(r, a, fs, 512, 50, 1000)
    assert c["media"] < 2 * c["referencia_independentes_1_sobre_K"]


def test_planura_branco_e_tonal():
    rng = np.random.default_rng(3)
    from scipy import signal
    f, p = signal.welch(rng.normal(size=2**16), 1.0, nperseg=1024)
    assert cor.planura_espectral(p[1:-1]) > 0.95
    tonal = np.full(100, 1e-6)
    tonal[10] = 1.0
    assert cor.planura_espectral(tonal) < 0.1


def test_estatisticas_ruido_gaussiano():
    rng = np.random.default_rng(5)
    r = rng.normal(0, 0.05, 2**18)
    e = cor.estatisticas_ruido(r, 48000, 4800)
    assert abs(e["curtose_excesso"]) < 0.05
    assert abs(e["assimetria"]) < 0.05
    assert e["rms_dbfs"] == pytest.approx(20 * np.log10(0.05), abs=0.05)
