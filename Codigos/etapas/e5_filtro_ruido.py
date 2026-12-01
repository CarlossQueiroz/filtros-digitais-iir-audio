"""Etapa 5 — Filtro digital de redução de ruído do Sinal 2 (PROMPT 2.5).

Fluxo:
  1. Integridade; leitura; modelo x2 = r + v, com r = g x1 (Etapa 2, situação A).
  2. Análise espectral do Sinal 2: DEP da música r e do ruído v (Welch).
  3. Escolha do TIPO e das bordas pelo critério do menor erro quadrático
     médio (MSE) em relação à referência: para um filtro ideal de banda
     [f1, f2), MSE = (música fora da banda) + (ruído dentro da banda).
  4. Comparação das aproximações: menor ordem cujo SNR previsto fica a até
     0,1 dB do filtro ideal (resolução de nível adotada no projeto).
  5. Projeto (Fase 3), discretização bilinear com pré-distorção (Fase 4a) e
     implementação em cascata FD-II (decisão da Fase 4c).
  6. Filtragem do Sinal 2 inteiro com a implementação própria (e, por
     linearidade, de r e de v separadamente).
  7. Métricas dos níveis 1, 2 e 3 (Seção 6) e componentes musicais afetados.

Uso:  .venv/Scripts/python.exe codigo/etapas/e5_filtro_ruido.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from pds import analogico as an, config, discretizacao as dz, espectro, estruturas as es  # noqa: E402
from pds import graficos, io_audio, metricas as mt, tabelas  # noqa: E402

PARAMETROS = {
    "welch_nperseg": {"valor": 32768, "justificativa": "Mesma resolução da Etapa 2 (df = 1,465 Hz)."},
    "criterio_projeto": {
        "valor": "mínimo MSE previsto em relação à referência r = g x1",
        "justificativa": "O PROMPT 2.5 pede 'a melhor relação possível entre redução de ruído e preservação "
                         "das características musicais'. O MSE soma exatamente as duas perdas: a música "
                         "removida (S_r |1-H|^2) e o ruído que permanece (S_v |H|^2). Com a situação A "
                         "(Etapa 2) a referência existe e o critério pode ser calculado.",
    },
    "resolucao_db": {
        "valor": 0.1,
        "justificativa": "Resolução de nível adotada nas tabelas do projeto (Etapa 2, critério C3). Ganhos "
                         "menores que 0,1 dB não justificam aumentar a complexidade do filtro.",
    },
    "a_p_db": {"valor": 1.0, "justificativa": "Mesmo critério da Etapa 3 (IC95 da DEP de Welch); define a borda f_p."},
    "busca_f1_hz": {"valor": [0.0, 300.0], "justificativa": "Abaixo da fundamental mais grave da tuba (73 Hz) com folga."},
    "busca_f2_hz": {"valor": [500.0, 12000.0], "justificativa": "Da região da tuba até metade da banda."},
    "ordem_max": {"valor": 30, "justificativa": "Limite da busca de ordem por aproximação."},
}

FAIXAS_RUIDO_ETAPA2 = (44.2, 2828.4)  # SNR por oitava negativa fora deste intervalo (tab_e2_snr_oitavas)


def predistorcer(f, fs):
    return an.frequencia_predistorcida(np.minimum(f, fs / 2 * (1 - 1e-9)), fs)


def modulo_digital(zpk_pre, f, fs):
    """|H(e^{j2 pi f/fs})| de um filtro obtido pela bilinear de H'_a = |H'_a(j 2 pi F'(f))| (V1, Fase 4d)."""
    return np.abs(an.resposta_frequencia(*zpk_pre, 2 * np.pi * predistorcer(f, fs)))


def projeto_por_parametros(aprox, n, p1, p2, fs):
    """H'_a (pré-distorcido) de um passa-baixas, a partir dos parâmetros digitais da busca."""
    if aprox == "butterworth":                   # p1 = fc (-3 dB)
        return an.pb_para_pb(*an.prototipo_butterworth(n), 2 * np.pi * predistorcer(p1, fs))
    if aprox == "chebyshev1":                    # p1 = fp (Ap = 1 dB)
        return an.pb_para_pb(*an.prototipo_chebyshev1(n, 1.0), 2 * np.pi * predistorcer(p1, fs))
    if aprox == "chebyshev2":                    # p1 = fst, p2 = As
        return an.pb_para_pb(*an.prototipo_chebyshev2(n, p2), 2 * np.pi * predistorcer(p1, fs))
    if aprox == "eliptico":                      # p1 = fp, p2 = As (referência scipy)
        return signal.ellip(n, 1.0, p2, 2 * np.pi * predistorcer(p1, fs), "lowpass", analog=True, output="zpk")
    raise ValueError(aprox)


GRADES = {
    "butterworth": (np.arange(1500, 3001, 10.0), [None]),
    "chebyshev1": (np.arange(1500, 2601, 10.0), [None]),
    "chebyshev2": (np.arange(1750, 3201, 20.0), np.arange(16, 81, 2.0)),
    "eliptico": (np.arange(1600, 2401, 20.0), np.arange(16, 81, 2.0)),
}


def melhor_projeto(aprox, n, f, s_r, s_v, df, pr, fs, grade=None):
    g1, g2 = grade if grade is not None else GRADES[aprox]
    melhor = (-np.inf, None, None)
    for p1 in g1:
        for p2 in g2:
            h = modulo_digital(projeto_por_parametros(aprox, n, p1, p2, fs), f, fs)
            snr = 10 * np.log10(pr / mt.mse_previsto(s_r, s_v, h, df))
            if snr > melhor[0]:
                melhor = (snr, p1, p2)
    return melhor


def main() -> int:
    print("== Etapa 5: filtro digital de redução de ruído ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")
    arquivos = []
    v = lambda k: PARAMETROS[k]["valor"]  # noqa: E731

    cor = json.loads((config.DIR_INTERMEDIARIOS / "e2_correspondencia_ruido.json").read_text(encoding="utf-8"))
    e1 = json.loads((config.DIR_INTERMEDIARIOS / "e1_caracterizacao.json").read_text(encoding="utf-8"))
    dec = json.loads((config.DIR_PARAMETROS / "e4c_decisao_estrutura.json").read_text(encoding="utf-8"))
    picos1 = pd.read_csv(config.DIR_TABELAS / "tab_e2_picos_sinal1.csv")
    picos2 = pd.read_csv(config.DIR_TABELAS / "tab_e2_picos_sinal2.csv")
    g = float(cor["criterios"]["C3"]["evidencia"]["ganho_global"])
    fs, a1 = io_audio.ler_wav(config.caminho_original("sinal1"))
    _, a2 = io_audio.ler_wav(config.caminho_original("sinal2"))
    fs = float(fs)
    nyq = fs / 2
    x1 = espectro.remover_dc(io_audio.para_ponto_flutuante(a1))
    x2 = espectro.remover_dc(io_audio.para_ponto_flutuante(a2))
    r = g * x1           # referência: a música como aparece no Sinal 2
    ruido = x2 - r       # ruído (resíduo da Etapa 2)

    # ------------------------------------------------ 2. espectro do Sinal 2
    nseg = int(v("welch_nperseg"))
    f, s_r = espectro.dep_welch(r, fs, nseg)
    _, s_v = espectro.dep_welch(ruido, fs, nseg)
    _, s_2 = espectro.dep_welch(x2, fs, nseg)
    df = f[1] - f[0]
    pr = float(np.sum(s_r) * df)

    # ------------------------------------------------ 3. tipo e bordas
    f1c = np.arange(v("busca_f1_hz")[0], v("busca_f1_hz")[1] + df, df)
    f2c = np.arange(v("busca_f2_hz")[0], v("busca_f2_hz")[1] + df, df)
    f1_bp, f2_bp, mse_bp, _ = mt.banda_ideal_otima(f, s_r, s_v, f1c, f2c)
    _, f2_lp, mse_lp, _ = mt.banda_ideal_otima(f, s_r, s_v, np.array([0.0]), f2c)
    snr_in = 10 * np.log10(pr / (np.sum(s_v) * df))
    snr_bp, snr_lp = 10 * np.log10(pr / mse_bp), 10 * np.log10(pr / mse_lp)
    ganho_pa = snr_bp - snr_lp
    tipo = "passa-faixa" if ganho_pa >= v("resolucao_db") else "passa-baixas"

    def resumo_banda(nome, fa, fb):
        dentro = (f >= fa) & (f < fb)
        m = pr - np.sum(s_r[dentro]) * df + np.sum(s_v[dentro]) * df
        return {"opcao": nome, "f1_hz": round(fa, 2), "f2_hz": round(fb, 2),
                "snr_previsto_db": round(10 * np.log10(pr / m), 3),
                "musica_preservada_pct": round(100 * np.sum(s_r[dentro]) * df / pr, 4),
                "ruido_remanescente_pct": round(100 * np.sum(s_v[dentro]) / np.sum(s_v), 3)}

    h2_harm = float(picos2[picos2["f_hz"] > f2_lp]["f_hz"].max()) if (picos2["f_hz"] > f2_lp).any() else np.nan
    opcoes = [resumo_banda("Sem filtro", 0.0, nyq + 1),
              resumo_banda("Passa-faixa ideal ótimo", f1_bp, f2_bp),
              resumo_banda("Passa-baixas ideal ótimo", 0.0, f2_lp),
              resumo_banda("Passa-baixas ideal até a SNR por oitava < 0 (Etapa 2)", 0.0, FAIXAS_RUIDO_ETAPA2[1]),
              resumo_banda("Passa-baixas ideal até o componente mais agudo detectado no Sinal 2", 0.0, h2_harm + 2 * df),
              resumo_banda("Passa-baixas ideal em 8 kHz", 0.0, 8000.0)]
    df_opc = pd.DataFrame(opcoes)
    arquivos.append(tabelas.salvar_tabela_csv(df_opc, "tab_e5_selecao_banda"))

    # ------------------------------------------------ 4. aproximações e ordem
    alvo = snr_lp - v("resolucao_db")
    linhas_ap, melhores = [], {}
    for aprox in ("butterworth", "chebyshev1", "chebyshev2", "eliptico"):
        for n in range(2, int(v("ordem_max")) + 1):
            snr, p1, p2 = melhor_projeto(aprox, n, f, s_r, s_v, df, pr, fs)
            if snr >= alvo:
                break
        melhores[aprox] = (n, p1, p2, snr)
        linhas_ap.append({"aproximacao": aprox, "ordem_minima": n, "parametro_1_hz": p1,
                          "parametro_2_db": p2, "snr_previsto_db": round(snr, 3), "atinge_alvo": bool(snr >= alvo)})
        print(f"  {aprox}: N = {n}, SNR previsto = {snr:.3f} dB")
    df_ap = pd.DataFrame(linhas_ap)
    # banda passante monotônica (critério da Etapa 3) para cada candidata
    for i, row in df_ap.iterrows():
        n, p1, p2, _ = melhores[row["aproximacao"]]
        h = modulo_digital(projeto_por_parametros(row["aproximacao"], n, p1, p2, fs), f[f <= 1700], fs)
        df_ap.loc[i, "passante_monotonica_ate_1700Hz"] = bool(np.all(np.diff(h) <= 1e-12))
    arquivos.append(tabelas.salvar_tabela_csv(df_ap, "tab_e5_comparacao_aproximacoes"))
    cand = df_ap[df_ap["atinge_alvo"] & df_ap["passante_monotonica_ate_1700Hz"] & (df_ap["aproximacao"] != "eliptico")]
    aprox_sel = str(cand.sort_values("ordem_minima").iloc[0]["aproximacao"])
    n_sel = int(cand.sort_values("ordem_minima").iloc[0]["ordem_minima"])
    if aprox_sel != "chebyshev2":
        raise RuntimeError("O refinamento abaixo assume Chebyshev II; revise o script.")
    # refinamento local da Chebyshev II
    _, p1, p2, _ = melhores[aprox_sel]
    snr_ref, fst, a_s = melhor_projeto(aprox_sel, n_sel, f, s_r, s_v, df, pr, fs,
                                      grade=(np.arange(p1 - 20, p1 + 20.1, 1.0), np.arange(p2 - 2, p2 + 2.01, 0.25)))
    zpk_busca = projeto_por_parametros(aprox_sel, n_sel, fst, a_s, fs)
    a_p = float(v("a_p_db"))
    fp = brentq(lambda x: -20 * np.log10(modulo_digital(zpk_busca, np.array([x]), fs)[0]) - a_p, 200.0, fst)

    # ------------------------------------------------ 5. projeto e discretização
    h_a = an.projetar("passa-baixas", aprox_sel, fp, fst, a_p, a_s, n=n_sel)
    h_pre = an.projetar("passa-baixas", aprox_sel, float(an.frequencia_predistorcida(fp, fs)),
                        float(an.frequencia_predistorcida(fst, fs)), a_p, a_s, n=n_sel)
    z, p, k = h_pre["zpk"]
    secoes, kk = an.secoes_segunda_ordem(z, p, k)
    secoes, g_res = an.normalizar_secoes(secoes, kk, "passa-baixas")
    sos, g_d = dz.cascata_bilinear(secoes, g_res, fs)
    zd, pd_, kd = dz.bilinear_zpk(z, p, k, fs)
    zr, pr_ref, kr = signal.bilinear_zpk(z, p, k, fs)
    om = np.linspace(1e-4, np.pi - 1e-4, 20000)
    err_ref = float(np.max(np.abs(dz.resposta_sos(sos, g_d, om) - signal.freqz_zpk(zr, pr_ref, kr, worN=om)[1])))
    f_grade = np.unique(np.concatenate([np.linspace(0, nyq, 48001), [fp, fst]]))
    a_dig = -20 * np.log10(np.maximum(np.abs(dz.resposta_sos(sos, g_d, 2 * np.pi * f_grade / fs)), 1e-300))
    a_max_pass, a_min_rej = float(a_dig[f_grade <= fp].max()), float(a_dig[f_grade >= fst].min())
    n_formula = an.ordem_chebyshev(a_p, a_s, float(an.frequencia_predistorcida(fst, fs) / an.frequencia_predistorcida(fp, fs)))
    tau_pass = dz.atraso_grupo_z(zd, pd_, 2 * np.pi * f_grade[(f_grade > 0) & (f_grade <= fp)] / fs) / fs * 1e3

    # ------------------------------------------------ 6. filtragem (implementação própria)
    estrutura = dec["estrutura_adotada"].split()[-1]   # "FD-II"
    y = es.cascata(sos, g_d, x2, estrutura)
    y_r = es.cascata(sos, g_d, r, estrutura)
    y_v = es.cascata(sos, g_d, ruido, estrutura)
    err_sosfilt = float(np.max(np.abs(y - g_d * signal.sosfilt(sos, x2))))
    err_linear = float(np.max(np.abs(y - (y_r + y_v))))

    # ------------------------------------------------ 7. métricas
    h_mod_prev = np.abs(dz.resposta_sos(sos, g_d, 2 * np.pi * f / fs))  # |H| na grade da DEP
    d = mt.atraso_otimo(r, y, 400)
    r_al, y_al = mt.alinhar(r, y, d)
    _, x2_al = mt.alinhar(r, x2, 0)
    _, yr_al = mt.alinhar(r, y_r, d)
    _, yv_al = mt.alinhar(r, y_v, d)
    metr = []

    def m_(nivel, nome, antes, depois, unidade, obs=""):
        metr.append({"nivel": nivel, "metrica": nome, "antes": antes, "depois": depois,
                     "variacao": (depois - antes) if (antes is not None and depois is not None) else None,
                     "unidade": unidade, "observacao": obs})

    snr_a, snr_d = mt.snr_referencia(r, x2), mt.snr_referencia(r_al, y_al)
    m_(3, "SNR em relação à referência", snr_a, snr_d, "dB", f"atraso compensado: {d} amostras ({d / fs * 1e3:.2f} ms)")
    m_(3, "MSE", mt.mse(r, x2), mt.mse(r_al, y_al), "FS²")
    m_(3, "Coeficiente de correlação", mt.correlacao(r, x2), mt.correlacao(r_al, y_al), "—")
    m_(3, "Parcela do erro: música alterada pelo filtro, r - H{r}", None,
       10 * np.log10(np.mean((r_al - yr_al) ** 2)), "dBFS", "inclui a fase não linear do IIR")
    m_(3, "Parcela do erro: ruído remanescente, H{v}", 10 * np.log10(np.mean(ruido**2)),
       10 * np.log10(np.mean(yv_al**2)), "dBFS")
    # Decomposição do efeito da fase (análise NÃO causal, aplicada só à referência):
    # r_fase = IFFT{ R(k) e^{j arg H(k)} } é a referência com a mesma fase (e atraso)
    # do filtro, mas sem alteração de módulo. Assim:
    #   r - y     = (r - r_fase) + (r_fase - y)
    #               efeito da fase   efeito do módulo + ruído remanescente
    n_tot = len(r)
    fase_h = np.angle(dz.resposta_sos(sos, g_d, 2 * np.pi * np.arange(n_tot // 2 + 1) / n_tot))
    r_fase = np.fft.irfft(np.fft.rfft(r) * np.exp(1j * fase_h), n_tot)
    m_(3, "SNR em relação à referência com a fase do filtro (análise não causal)", snr_a,
       mt.snr_referencia(r_fase, y), "dB", "isola o efeito do módulo e do ruído; a fase é a do próprio filtro")
    m_(3, "Parcela do erro: fase não linear, r - r_fase (alinhado)", None,
       10 * np.log10(np.mean((r_al - r_fase[d:]) ** 2)), "dBFS", f"com o mesmo atraso único de {d} amostras")
    m_(3, "Parcela do erro: módulo do filtro sobre a música, r_fase - H{r}", None,
       10 * np.log10(np.mean((r_fase - y_r) ** 2)), "dBFS",
       f"previsto pelo módulo: {10 * np.log10(np.sum(s_r * (1 - h_mod_prev) ** 2) * df):.2f} dBFS")
    m_(2, "SNR das componentes, P(H{r})/P(H{v})", 10 * np.log10(np.mean(r**2) / np.mean(ruido**2)),
       10 * np.log10(np.mean(y_r**2) / np.mean(y_v**2)), "dB", "referência filtrada: não penaliza a distorção linear")
    _, s_y = espectro.dep_welch(y, fs, nseg)
    valida = (f >= 20) & (f <= 16000)
    m_(2, "Distância espectral log. à referência (20 Hz–16 kHz)", mt.distancia_espectral_log(s_2, s_r, valida),
       mt.distancia_espectral_log(s_y, s_r, valida), "dB")
    faixas = [(0.0, FAIXAS_RUIDO_ETAPA2[0]), FAIXAS_RUIDO_ETAPA2, (FAIXAS_RUIDO_ETAPA2[1], nyq + 1)]
    pa, pd2 = mt.potencia_faixas(x2, fs, faixas), mt.potencia_faixas(y, fs, faixas)
    for (fa, fb), e_a, e_d, nome in zip(faixas, pa, pd2, ("ruído (< 44 Hz)", "musical (44 Hz–2,83 kHz)", "ruído (> 2,83 kHz)")):
        m_(1, f"Energia do Sinal 2 na faixa {nome}", 10 * np.log10(e_a), 10 * np.log10(e_d), "dBFS")
    m_(1, "Energia total do Sinal 2", 10 * np.log10(np.mean(x2**2)), 10 * np.log10(np.mean(y**2)), "dBFS")
    f_p, piso_a = mt.piso_ruido_stft(x2, fs)
    _, piso_d = mt.piso_ruido_stft(y, fs)
    for fa, fb in ((2828.4, 16000.0), (5000.0, 20000.0)):
        mk = (f_p >= fa) & (f_p <= fb)
        m_(1, f"Piso de ruído (P10 da STFT), mediana {fa:g}–{fb:g} Hz", 10 * np.log10(np.median(piso_a[mk])),
           10 * np.log10(np.median(piso_d[mk])), "dB re FS²/Hz")
    # trechos sem música (zeros do Sinal 1): fim do arquivo, depois do transitório do filtro
    n_fim = int(e1["sinais"]["sinal1"]["estatisticas"]["nulas_no_fim"])
    ini_fim = len(x2) - n_fim + 3000
    m_(1, "RMS no trecho final sem música (ruído puro)", 20 * np.log10(np.std(x2[ini_fim:])),
       20 * np.log10(np.std(y[ini_fim:])), "dBFS", f"últimas {len(x2) - ini_fim} amostras")
    df_m = pd.DataFrame(metr)
    arquivos.append(tabelas.salvar_tabela_csv(df_m, "tab_e5_metricas"))

    # componentes musicais (49 picos do Sinal 1)
    att = -20 * np.log10(modulo_digital(h_pre["zpk"], picos1["f_hz"].to_numpy(), fs))
    df_c = picos1[["f_hz", "amplitude_dbfs", "nota_proxima", "presente_no_outro_sinal"]].copy()
    df_c = df_c.rename(columns={"presente_no_outro_sinal": "detectado_no_sinal2"})
    df_c["atenuacao_filtro_db"] = np.round(att, 2)
    df_c["nivel_apos_filtro_dbfs"] = np.round(df_c["amplitude_dbfs"] - att, 2)
    df_c["situacao"] = np.where(att <= a_p + 1e-9, "preservado (≤ 1 dB)", np.where(att < a_s - 1e-9, "atenuado (transição)", "removido (≥ As)"))
    arquivos.append(tabelas.salvar_tabela_csv(df_c, "tab_e5_componentes"))

    # SNR por oitava antes/depois (decomposição exata por linearidade)
    oit = [(a, b) for a, _, b in espectro.faixas_oitava(20.0, nyq) if a >= 20 * 0.7]
    pr_a, pv_a = mt.potencia_faixas(r, fs, oit), mt.potencia_faixas(ruido, fs, oit)
    pr_d, pv_d = mt.potencia_faixas(y_r, fs, oit), mt.potencia_faixas(y_v, fs, oit)
    df_o = pd.DataFrame({"f_inf_hz": [round(a, 1) for a, _ in oit], "f_sup_hz": [round(min(b, nyq), 1) for _, b in oit],
                         "snr_antes_db": [round(10 * np.log10(a / b), 2) for a, b in zip(pr_a, pv_a)],
                         "snr_depois_db": [round(10 * np.log10(a / b), 2) for a, b in zip(pr_d, pv_d)],
                         "ruido_reducao_db": [round(10 * np.log10(b / a), 2) for a, b in zip(pv_a, pv_d)],
                         "musica_variacao_db": [round(10 * np.log10(b / a), 2) for a, b in zip(pr_a, pr_d)]})
    arquivos.append(tabelas.salvar_tabela_csv(df_o, "tab_e5_snr_oitavas"))

    # especificação e coeficientes
    esp = {"tipo": tipo, "aproximacao": aprox_sel, "ordem": n_sel, "f_p_hz": fp, "f_st_hz": fst, "a_p_db": a_p,
           "a_s_db": a_s, "ordem_pela_formula": n_formula, "f_p_predistorcida_hz": float(an.frequencia_predistorcida(fp, fs)),
           "f_st_predistorcida_hz": float(an.frequencia_predistorcida(fst, fs)),
           "a_max_banda_passante_digital_db": a_max_pass, "a_min_banda_rejeicao_digital_db": a_min_rej,
           "maior_raio_polo": float(np.max(np.abs(pd_))), "tau_max_banda_passante_ms": float(tau_pass.max()),
           "estrutura": dec["estrutura_adotada"], "snr_previsto_db": snr_ref, "alvo_snr_previsto_db": alvo,
           "erro_cascata_vs_scipy": err_ref}
    df_esp = pd.DataFrame([{k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in esp.items()
                            if k_ != "ordem_pela_formula"}])
    arquivos.append(tabelas.salvar_tabela_csv(df_esp, "tab_e5_especificacao"))
    df_sos = pd.DataFrame([{"secao": i, "b0": l[0], "b1": l[1], "b2": l[2], "a1": l[4], "a2": l[5]}
                           for i, l in enumerate(sos, 1)])
    arquivos.append(tabelas.salvar_tabela_csv(df_sos, "tab_e5_coeficientes_sos"))

    # -------------------------------------------------------------- figuras
    graficos.configurar_estilo_ieee()
    h_plot = np.abs(dz.resposta_sos(sos, g_d, 2 * np.pi * f / fs))
    fig, eixos = plt.subplots(2, 1, figsize=(graficos.LARGURA_COLUNA_IN, 3.8))
    eixos[0].semilogx(f[1:], 10 * np.log10(s_r[1:]), color="black", label="Música r = g·x1")
    eixos[0].semilogx(f[1:], 10 * np.log10(s_v[1:]), color="0.6", label="Ruído v")
    eixos[0].axvline(f2_lp, color="black", ls="--", lw=0.6)
    eixos[0].text(f2_lp * 1.08, -45, f"$f_2^*$ = {f2_lp:.0f} Hz".replace(".", ","), fontsize=6.5)
    graficos.eixo_frequencia_log(eixos[0], 20, nyq)
    eixos[0].set_ylim(-150, -20)
    eixos[0].set_ylabel("DEP (dB re FS²/Hz)")
    eixos[0].legend(loc="lower left", frameon=False, fontsize=6)
    eixos[0].set_title("(a) Música e ruído no Sinal 2", loc="left")
    f2s = f[(f >= 500) & (f <= 12000)]
    cr = np.concatenate([[0.0], np.cumsum(s_r) * df])
    cv = np.concatenate([[0.0], np.cumsum(s_v) * df])
    i2 = np.searchsorted(f, f2s)
    snr_curva = 10 * np.log10(pr / (pr - cr[i2] + cv[i2]))
    eixos[1].semilogx(f2s, snr_curva, color="black")
    eixos[1].axhline(snr_in, color="0.6", ls=":", lw=0.6)
    eixos[1].text(600, snr_in + 0.4, f"sem filtro: {snr_in:.2f} dB".replace(".", ","), fontsize=6)
    eixos[1].plot([f2_lp], [snr_lp], "o", color="black", ms=3)
    graficos.eixo_frequencia_log(eixos[1], 500, 12000)
    eixos[1].set_xlabel("Frequência f (Hz)")
    eixos[1].set_ylabel("SNR prevista (dB)")
    eixos[1].set_title("(b) Passa-baixas ideal: SNR prevista × borda $f_2$", loc="left")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e5_criterio_banda")

    fig, eixos = plt.subplots(2, 1, figsize=(graficos.LARGURA_COLUNA_IN, 3.6))
    fz = np.linspace(1, 6000, 6000)
    hd = np.abs(dz.resposta_sos(sos, g_d, 2 * np.pi * fz / fs))
    ha = np.abs(an.resposta_frequencia(*h_a["zpk"], 2 * np.pi * fz))
    eixos[0].fill_between([0, fp], -100, -a_p, color="0.88", lw=0)
    eixos[0].fill_between([fst, 6000], -a_s, 5, color="0.88", lw=0)
    eixos[0].plot(fz, 20 * np.log10(ha), color="0.5", ls="--", label=r"Analógico $|H_a(j2\pi f)|$")
    eixos[0].plot(fz, 20 * np.log10(hd), color="black", label="Digital (cascata FD-II)")
    eixos[0].set_ylim(-100, 5)
    eixos[0].set_xlim(0, 6000)
    eixos[0].set_ylabel("Módulo (dB)")
    eixos[0].set_xlabel("Frequência f (Hz)")
    eixos[0].legend(loc="upper right", frameon=False, fontsize=6)
    eixos[0].set_title(f"(a) Chebyshev II, N = {n_sel}: módulo e máscara", loc="left")
    fpp = f_grade[(f_grade > 0) & (f_grade <= fp)]
    eixos[1].plot(fpp, tau_pass, color="black")
    eixos[1].set_xlabel("Frequência f (Hz)")
    eixos[1].set_ylabel("Atraso de grupo (ms)")
    eixos[1].set_title("(b) Atraso de grupo na banda passante", loc="left")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e5_resposta_filtro")

    fig, eixo = plt.subplots(figsize=(graficos.LARGURA_COLUNA_IN, 2.4))
    eixo.semilogx(f[1:], 10 * np.log10(s_2[1:]), color="0.7", label="Sinal 2 (contaminado)")
    eixo.semilogx(f[1:], 10 * np.log10(s_y[1:]), color="black", label="Sinal 2 filtrado")
    eixo.semilogx(f[1:], 10 * np.log10(s_r[1:]), color="0.35", ls=":", label="Referência g·Sinal 1")
    graficos.eixo_frequencia_log(eixo, 20, nyq)
    eixo.set_ylim(-160, -20)
    eixo.set_xlabel("Frequência f (Hz)")
    eixo.set_ylabel("DEP (dB re FS²/Hz)")
    eixo.legend(loc="lower left", frameon=False, fontsize=6)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e5_espectros")

    fig, eixos = plt.subplots(3, 1, figsize=(graficos.LARGURA_COLUNA_IN, 4.2))
    t = np.arange(len(x2)) / fs
    eixos[0].plot(t[::10], x2[::10], color="0.7", lw=0.3, label="Sinal 2")
    eixos[0].plot(t[::10], y[::10], color="black", lw=0.3, label="Sinal 2 filtrado")
    eixos[0].set_xlim(0, t[-1])
    eixos[0].set_ylabel("Amplitude (FS)")
    eixos[0].set_xlabel("Tempo (s)")
    eixos[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=6, ncol=2)
    eixos[0].set_title("(a) Sinal inteiro", loc="left")
    centro = int(np.argmax(np.convolve(np.abs(r), np.ones(int(0.02 * fs)), "valid")))
    jan = slice(centro, centro + int(0.02 * fs))
    tt = (np.arange(jan.stop - jan.start)) / fs * 1e3
    eixos[1].plot(tt, x2[jan], color="0.7", label="Sinal 2")
    eixos[1].plot(tt, r[jan], color="0.3", ls=":", label="Referência g·x1")
    eixos[1].plot(tt, y[jan.start + d:jan.stop + d], color="black", label="Filtrado (atraso compensado)")
    eixos[1].set_ylabel("Amplitude (FS)")
    eixos[1].set_xlabel(f"Tempo a partir de {centro / fs:.2f} s (ms)".replace(".", ","))
    eixos[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=5.5, ncol=3)
    eixos[1].set_title("(b)", loc="left")
    fim = slice(ini_fim, len(x2))
    tf = np.arange(fim.stop - fim.start) / fs * 1e3
    eixos[2].plot(tf, x2[fim], color="0.7", label="Sinal 2")
    eixos[2].plot(tf, y[fim], color="black", label="Sinal 2 filtrado")
    eixos[2].set_ylabel("Amplitude (FS)")
    eixos[2].set_xlabel("Tempo no trecho final sem música (ms)")
    eixos[2].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=6, ncol=2)
    eixos[2].set_title("(c)", loc="left")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e5_formas_onda")

    fig, eixos = plt.subplots(2, 1, figsize=(graficos.LARGURA_COLUNA_IN, 3.6), sharex=True)
    for ax, sig, titulo in zip(eixos, (x2, y), ("(a) Sinal 2", "(b) Sinal 2 filtrado")):
        fe, te, se = espectro.espectrograma(sig, fs, 4096, 0.75)
        im = ax.pcolormesh(te, fe, 10 * np.log10(se + 1e-20), shading="auto", cmap="gray_r", vmin=-130, vmax=-40,
                           rasterized=True)
        ax.set_ylim(0, 8000)
        ax.set_ylabel("Frequência (Hz)")
        ax.set_title(titulo, loc="left")
    eixos[-1].set_xlabel("Tempo (s)")
    fig.colorbar(im, ax=eixos, label="DEP (dB re FS²/Hz)", shrink=0.8)
    arquivos += graficos.salvar_figura(fig, "fig_e5_espectrogramas")

    fig, eixo = plt.subplots(figsize=(graficos.LARGURA_COLUNA_IN, 2.3))
    xb = np.arange(len(df_o))
    eixo.bar(xb - 0.2, df_o["snr_antes_db"], 0.4, color="0.7", label="Antes")
    eixo.bar(xb + 0.2, df_o["snr_depois_db"], 0.4, color="black", label="Depois")
    eixo.axhline(0, color="black", lw=0.5)
    eixo.set_xticks(xb)
    eixo.set_xticklabels([f"{(a * b) ** 0.5 / 1000:.2g}".replace(".", ",") for a, b in zip(df_o["f_inf_hz"], df_o["f_sup_hz"])],
                         fontsize=6)
    eixo.set_xlabel("Frequência central da oitava (kHz)")
    eixo.set_ylabel("SNR (dB)")
    eixo.legend(loc="lower left", frameon=False, fontsize=6)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e5_snr_oitavas")

    # ------------------------------------------------------------ gravação
    io_audio.garantir_caminho_gravacao(config.DIR_PARAMETROS / "e5_parametros_filtro_ruido.json").write_text(
        json.dumps({"gerado_em": datetime.now().isoformat(timespec="seconds"), "parametros": PARAMETROS,
                    "decisao_tipo": {"tipo": tipo, "ganho_do_corte_inferior_db": ganho_pa,
                                     "f1_otimo_hz": f1_bp, "f2_otimo_passa_faixa_hz": f2_bp, "f2_otimo_passa_baixas_hz": f2_lp},
                    "especificacao": esp}, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos.append(config.DIR_PARAMETROS / "e5_parametros_filtro_ruido.json")
    destino = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e5_filtro_ruido.json")
    destino.write_text(json.dumps({
        "gerado_em": datetime.now().isoformat(timespec="seconds"), "fs_hz": fs, "sos": sos.tolist(), "ganho": g_d,
        "zeros": {"re": np.real(zd).tolist(), "im": np.imag(zd).tolist()},
        "polos": {"re": np.real(pd_).tolist(), "im": np.imag(pd_).tolist()},
        "H_a": {"zeros_re": np.real(h_a["zpk"][0]).tolist(), "zeros_im": np.imag(h_a["zpk"][0]).tolist(),
                "polos_re": np.real(h_a["zpk"][1]).tolist(), "polos_im": np.imag(h_a["zpk"][1]).tolist(), "k": h_a["zpk"][2]},
        "verificacoes": {"cascata_propria_vs_sosfilt_max": err_sosfilt, "linearidade_max": err_linear,
                         "cascata_vs_bilinear_zpk_scipy": err_ref},
        "atraso_compensado_amostras": d}, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos.append(destino)
    d3 = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e5_sinal2_filtrado.npz")
    np.savez(d3, y=y, fs=fs, atraso_amostras=d)
    arquivos.append(d3)

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK\n")
    pd.set_option("display.width", 250)
    print(f"SNR de entrada (DEP): {snr_in:.3f} dB")
    print(f"Ótimo passa-faixa ideal: [{f1_bp:.2f}, {f2_bp:.2f}) Hz, SNR {snr_bp:.3f} dB")
    print(f"Ótimo passa-baixas ideal: f2 = {f2_lp:.2f} Hz, SNR {snr_lp:.3f} dB; ganho do corte inferior = {ganho_pa:.3f} dB -> {tipo}")
    print("\nOpções:\n" + df_opc.to_string(index=False))
    print("\nAproximações:\n" + df_ap.to_string(index=False))
    print("\nEspecificação:", json.dumps(esp, ensure_ascii=False, default=float, indent=1))
    print("\nSOS:\n" + df_sos.to_string(index=False))
    print(f"\nVerificações: própria×sosfilt {err_sosfilt:.2e}; linearidade {err_linear:.2e}; cascata×scipy {err_ref:.2e}")
    print("\nMétricas:\n" + df_m.to_string(index=False))
    print("\nSNR por oitava:\n" + df_o.to_string(index=False))
    print("\nComponentes não preservados:\n" + df_c[df_c["situacao"] != "preservado (≤ 1 dB)"].to_string(index=False))
    print("\nArquivos gerados:")
    for q in arquivos:
        print("  ", Path(q).relative_to(config.RAIZ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
