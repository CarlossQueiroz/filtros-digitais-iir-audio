"""Etapa 2 (parte B) — Correspondência entre os sinais (C1–C6) e caracterização do ruído.

Modelo testado: x2[n] = g x1[n - d] + v[n]   (hipótese, não premissa)

Fluxo:
  1. Integridade dos originais.
  2. C1 (formato) a partir da caracterização da Etapa 1.
  3. C2 (mesmo conteúdo musical) a partir dos picos da Etapa 2.
  4. C4 (atraso único e estável) e C3 (ganho estável): correlação cruzada
     global e por segmentos; ganho de mínimos quadrados.
  5. C5 (resíduo compatível com ruído): coerência resíduo–Sinal 1, nível do
     resíduo x nível dos trechos sem música, ausência de picos tonais.
  6. C6 (significância): IC de 95 % da DEP de Welch.
  7. Classificação A/B/C (PLANEJAMENTO_FASE0.md, Seção 5.3).
  8. Caracterização do ruído (nível de evidência mais alto disponível).

Os limiares estão em LIMIARES, com justificativa, e são gravados em
dados/parametros/e2_criterios_correspondencia.json.
Uso:  .venv/Scripts/python.exe codigo/etapas/e2_correspondencia_ruido.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from pds import config, correspondencia as cor, espectro, graficos, io_audio, tabelas  # noqa: E402

LIMIARES = {
    "segmento_s": {
        "valor": 2.0,
        "justificativa": "Segmentos de 2 s contêm várias notas (Figura do espectrograma) e "
                         "permitem testar a estabilidade de atraso e ganho ao longo do sinal "
                         "(9 segmentos completos).",
    },
    "exclusao_lobulo_principal_ms": {
        "valor": 1.0,
        "justificativa": "Região de +/- 1 ms em torno do pico tratada como lóbulo principal; "
                         "fora dela, máximos da correlação refletem periodicidades musicais "
                         "(ex.: período de notas graves, ~10 ms).",
    },
    "C3_dispersao_ganho_max": {
        "valor": 0.01,
        "justificativa": "Dispersão (máx - mín)/g <= 1 % (0,09 dB): menor que a resolução de "
                         "0,1 dB usada nas tabelas de nível.",
    },
    "C4_tolerancia_atraso_amostras": {
        "valor": 0,
        "justificativa": "Atraso idêntico em todos os segmentos: qualquer variação indicaria "
                         "deriva de taxa de amostragem ou edição.",
    },
    "C4_razao_secundario_pico_max": {
        "valor": 0.5,
        "justificativa": "O pico principal deve ser pelo menos o dobro de qualquer alinhamento "
                         "alternativo, tornando o atraso inequívoco.",
    },
    "C5_coerencia_fator_max": {
        "valor": 2.0,
        "justificativa": "Coerência média resíduo-Sinal 1 <= 2/K, sendo 1/K o viés esperado da "
                         "estimativa para sinais independentes (K segmentos).",
    },
    "C5_faixa_coerencia_hz": {
        "valor": [40.0, 2000.0],
        "justificativa": "Faixa onde está a maior parte da energia musical do Sinal 1 "
                         "(99 % abaixo de ~1,75 kHz; Etapa 2).",
    },
    "C5_nperseg_coerencia": {"valor": 8192, "justificativa": "df = 5,9 Hz; K ~ 227 segmentos."},
    "C5_diferenca_nivel_max_db": {
        "valor": 0.5,
        "justificativa": "Nível do resíduo e nível dos trechos sem música (estimativa "
                         "independente) devem coincidir em +/- 0,5 dB.",
    },
    "C5_proeminencia_pico_db": {
        "valor": 10.0,
        "justificativa": "Mesmo critério de componente tonal usado na detecção de picos musicais.",
    },
    "welch_nperseg_ruido": {
        "valor": 8192,
        "justificativa": "Para a DEP do ruído (banda larga) basta df = 5,9 Hz; mais segmentos "
                         "reduzem a variância.",
    },
    "trecho_silencio_nperseg": {
        "valor": 1024,
        "justificativa": "Trechos sem música são curtos (3328 e 7993 amostras); L = 1024 "
                         "permite várias médias.",
    },
}


def v(chave):
    return LIMIARES[chave]["valor"]


def main() -> int:
    print("== Etapa 2B: correspondência entre os sinais e caracterização do ruído ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")

    fs, a = io_audio.ler_wav(config.caminho_original("sinal1"))
    _, b = io_audio.ler_wav(config.caminho_original("sinal2"))
    x1 = espectro.remover_dc(io_audio.para_ponto_flutuante(a))
    x2 = espectro.remover_dc(io_audio.para_ponto_flutuante(b))
    criterios = {}

    # ---------------- C1: formato --------------------------------------------
    e1 = json.loads((config.DIR_INTERMEDIARIOS / "e1_caracterizacao.json").read_text(encoding="utf-8"))
    c1, c2_ = e1["sinais"]["sinal1"]["cabecalho"], e1["sinais"]["sinal2"]["cabecalho"]
    criterios["C1"] = {
        "descricao": "Mesma fs, canais e número de amostras",
        "evidencia": {k: [c1[k], c2_[k]] for k in ("fs_hz", "canais", "bits_por_amostra", "amostras_por_canal")},
        "satisfeito": all(c1[k] == c2_[k] for k in ("fs_hz", "canais", "amostras_por_canal")),
    }

    # ---------------- C2: mesmo conteúdo musical (picos) ----------------------
    p1 = pd.read_csv(config.DIR_TABELAS / "tab_e2_picos_sinal1.csv")
    p2 = pd.read_csv(config.DIR_TABELAS / "tab_e2_picos_sinal2.csv")
    ausentes = p2[~p2["presente_no_outro_sinal"]]["f_hz"].tolist()
    criterios["C2"] = {
        "descricao": "Todo pico tonal do Sinal 2 existe no Sinal 1 na mesma frequência (+/- df)",
        "evidencia": {"picos_sinal2": len(p2), "picos_sinal1": len(p1),
                      "picos_sinal2_ausentes_no_sinal1": ausentes},
        "satisfeito": len(ausentes) == 0,
    }

    # ---------------- C4 e C3: atraso e ganho --------------------------------
    exclusao = int(round(v("exclusao_lobulo_principal_ms") * 1e-3 * fs))
    lags, rho = cor.correlacao_normalizada(x2, x1)
    glob = cor.pico_correlacao(lags, rho, exclusao)
    seg = cor.analise_por_segmento(x2, x1, int(v("segmento_s") * fs), exclusao)
    atrasos = [s["atraso_amostras"] for s in seg]
    criterios["C4"] = {
        "descricao": "Atraso único, estável e inequívoco",
        "evidencia": {"atraso_global_amostras": glob["atraso_amostras"], "rho_pico_global": glob["rho_pico"],
                      "razao_secundario_pico": glob["razao_secundario_pico"],
                      "atraso_secundario_amostras": glob["atraso_secundario_amostras"],
                      "atrasos_segmentos": atrasos,
                      "rho_segmentos": [round(s["rho_pico"], 4) for s in seg]},
        "satisfeito": bool(all(abs(d - glob["atraso_amostras"]) <= v("C4_tolerancia_atraso_amostras") for d in atrasos)
                           and glob["razao_secundario_pico"] <= v("C4_razao_secundario_pico_max")),
    }
    a1, a2 = cor.alinhar(x2, x1, glob["atraso_amostras"])
    g = cor.ganho_minimos_quadrados(a2, a1)
    ganhos = [s["ganho_mq"] for s in seg]
    dispersao = (max(ganhos) - min(ganhos)) / g
    criterios["C3"] = {
        "descricao": "Ganho relativo estimável e estável",
        "evidencia": {"ganho_global": g, "ganho_global_db": 20 * np.log10(g),
                      "ganhos_segmentos": [round(x, 5) for x in ganhos], "dispersao_relativa": dispersao},
        "satisfeito": bool(dispersao <= v("C3_dispersao_ganho_max")),
    }

    # ---------------- C5: resíduo compatível com ruído -----------------------
    r = cor.residuo(a2, a1, g)
    f_inf, f_sup = v("C5_faixa_coerencia_hz")
    coer = cor.coerencia_media(r, a1, fs, v("C5_nperseg_coerencia"), f_inf, f_sup)
    # Trechos sem música: posições em que o Sinal 1 tem zeros digitais (Etapa 1)
    est1 = e1["sinais"]["sinal1"]["estatisticas"]
    n_ini, n_fim = est1["nulas_no_inicio"], est1["nulas_no_fim"]
    silencio = np.concatenate([b[:n_ini], b[-n_fim:]]).astype(float) / 32768.0
    silencio = silencio - np.mean(silencio)
    rms_r = 20 * np.log10(np.sqrt(np.mean(r**2)))
    rms_s = 20 * np.log10(np.sqrt(np.mean(silencio**2)))
    f_r, amp_r = espectro.amplitude_welch(r, fs, 32768)
    amp_r_db = 20 * np.log10(amp_r)
    picos_r = espectro.detectar_picos(f_r, amp_r_db, v("C5_proeminencia_pico_db"), 200.0, 20.0)
    criterios["C5"] = {
        "descricao": "Resíduo sem relação com a música e com nível igual ao dos trechos sem música",
        "evidencia": {"coerencia_media": coer["media"], "coerencia_maxima": coer["maximo"],
                      "referencia_1_sobre_K": coer["referencia_independentes_1_sobre_K"],
                      "segmentos_K": coer["segmentos"],
                      "rms_residuo_dbfs": rms_r, "rms_trechos_sem_musica_dbfs": rms_s,
                      "amostras_trechos_sem_musica": int(silencio.size),
                      "picos_tonais_no_residuo": int(picos_r.size)},
        "satisfeito": bool(coer["media"] <= v("C5_coerencia_fator_max") * coer["referencia_independentes_1_sobre_K"]
                           and abs(rms_r - rms_s) <= v("C5_diferenca_nivel_max_db")
                           and picos_r.size == 0),
    }

    # ---------------- C6: significância --------------------------------------
    nps = v("welch_nperseg_ruido")
    f_w, dep1 = espectro.dep_welch(x1, fs, nps)
    _, dep2 = espectro.dep_welch(x2, fs, nps)
    _, dep_r = espectro.dep_welch(r, fs, nps)
    nu = espectro.graus_liberdade_welch(x1.size, nps)
    ic = [10 * np.log10(q) for q in espectro.intervalo_confianca_dep(nu)]
    meia_largura = max(abs(ic[0]), abs(ic[1]))
    faixas = [bnd for bnd in espectro.faixas_oitava(20.0, fs / 2) if bnd[1] >= 20.0]
    linhas = []
    for fi, fc, fsup in faixas:
        pm = g**2 * espectro.energia_faixa(f_w, dep1, fi, fsup)   # música na escala do Sinal 2
        pr = espectro.energia_faixa(f_w, dep_r, fi, fsup)          # ruído (resíduo)
        p2b = espectro.energia_faixa(f_w, dep2, fi, fsup)
        dif = 10 * np.log10(p2b / pm)
        linhas.append({"f_inf_hz": round(fi, 1), "f_central_hz": round(fc, 1), "f_sup_hz": round(fsup, 1),
                       "musica_db": round(10 * np.log10(pm), 2), "ruido_db": round(10 * np.log10(pr), 2),
                       "snr_db": round(10 * np.log10(pm / pr), 2),
                       "sinal2_menos_musica_db": round(dif, 2),
                       "diferenca_significativa": bool(abs(dif) > meia_largura)})
    df_snr = pd.DataFrame(linhas)
    criterios["C6"] = {
        "descricao": "Diferenças espectrais usadas nas conclusões excedem a incerteza (IC 95 %)",
        "evidencia": {"graus_liberdade": nu, "ic95_db": ic, "meia_largura_conservadora_db": meia_largura,
                      "faixas_com_diferenca_significativa": df_snr[df_snr["diferenca_significativa"]]["f_central_hz"].tolist()},
        # As conclusões sobre o ruído usam o resíduo (C5) e as faixas com diferença significativa
        "satisfeito": bool(df_snr["diferenca_significativa"].any()),
    }

    # ---------------- Classificação ------------------------------------------
    ok = {k: c["satisfeito"] for k, c in criterios.items()}
    if all(ok.values()):
        situacao = "A"
    elif ok["C1"] and ok["C2"] and ok["C3"] and ok["C6"]:
        situacao = "B"
    else:
        situacao = "C"

    # ---------------- Caracterização do ruído --------------------------------
    est_r = cor.estatisticas_ruido(r, fs, fs // 2)
    m = (f_w >= 20) & (f_w <= fs / 2 - 100)
    f_s, dep_s = espectro.dep_welch(silencio, fs, v("trecho_silencio_nperseg"))
    ms = (f_s >= 20) & (f_s <= fs / 2 - 100)
    ruido = {
        "nivel_de_evidencia": "1 (trechos sem música) e 2 (resíduo após alinhamento), concordantes" if situacao == "A"
        else "1 (trechos sem música)",
        "residuo": {**est_r, "dep_media_db_hz": float(10 * np.log10(np.mean(dep_r[m]))),
                    "desvio_dep_db": float(np.std(10 * np.log10(dep_r[m]))),
                    "planura_espectral": cor.planura_espectral(dep_r[m])},
        "trechos_sem_musica": {"rms_dbfs": rms_s, "dep_media_db_hz": float(10 * np.log10(np.mean(dep_s[ms]))),
                               "planura_espectral": cor.planura_espectral(dep_s[ms]),
                               "curtose_excesso": float(stats.kurtosis(silencio)),
                               "assimetria": float(stats.skew(silencio))},
        "snr_global_sinal2_db": float(10 * np.log10(np.sum((g * a1) ** 2) / np.sum(r**2))) if situacao == "A" else None,
    }

    # ---------------- Saídas -------------------------------------------------
    df_seg = pd.DataFrame([{"inicio_s": round(s["inicio_amostra"] / fs, 1), "atraso_amostras": s["atraso_amostras"],
                            "rho_pico": round(s["rho_pico"], 4), "ganho_mq": round(s["ganho_mq"], 5)} for s in seg])
    df_crit = pd.DataFrame([{"criterio": k, "descricao": c["descricao"], "satisfeito": c["satisfeito"]}
                            for k, c in criterios.items()])
    arquivos = [tabelas.salvar_tabela_csv(df_seg, "tab_e2_segmentos_correspondencia"),
                tabelas.salvar_tabela_csv(df_crit, "tab_e2_criterios"),
                tabelas.salvar_tabela_csv(df_snr, "tab_e2_snr_oitavas")]

    import matplotlib.pyplot as plt
    graficos.configurar_estilo_ieee()
    # Figura: DEP do resíduo, dos trechos sem música e da música (Sinal 1 x g)
    fig, eixo = plt.subplots(figsize=(graficos.LARGURA_COLUNA_IN, 2.2))
    eixo.plot(f_w[1:], 10 * np.log10(g**2 * dep1[1:]), color="black", label="Música (g·Sinal 1)")
    eixo.plot(f_w[1:], 10 * np.log10(dep_r[1:]), color="tab:red", lw=0.5, label="Resíduo r[n]")
    eixo.plot(f_s[1:], 10 * np.log10(dep_s[1:]), color="tab:blue", lw=0.8, ls="--",
              label="Trechos sem música")
    graficos.eixo_frequencia_log(eixo, 20, fs / 2)
    eixo.set_xlabel("Frequência (Hz)")
    eixo.set_ylabel("DEP (dB re FS²/Hz)")
    eixo.set_ylim(-150, -20)
    eixo.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e2_ruido_dep")

    # Figura: histograma do resíduo x gaussiana de mesma variância
    fig, eixo = plt.subplots(figsize=(graficos.LARGURA_COLUNA_IN, 1.9))
    sigma = est_r["desvio_padrao"]
    eixo.hist(r, bins=200, density=True, color="0.6", label="Resíduo r[n]")
    xg = np.linspace(-5 * sigma, 5 * sigma, 400)
    eixo.plot(xg, stats.norm.pdf(xg, 0, sigma), color="black", label=f"Gaussiana (σ = {sigma:.4f} FS)".replace(".", ","))
    eixo.set_xlim(-5 * sigma, 5 * sigma)
    eixo.set_xlabel("Amplitude (FS)")
    eixo.set_ylabel("Densidade de probabilidade")
    eixo.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e2_ruido_histograma")

    io_audio.garantir_caminho_gravacao(config.DIR_PARAMETROS / "e2_criterios_correspondencia.json").write_text(
        json.dumps(LIMIARES, indent=2, ensure_ascii=False), encoding="utf-8")
    saida = {"gerado_em": datetime.now().isoformat(timespec="seconds"),
             "modelo": "x2[n] = g x1[n - d] + v[n]", "criterios": criterios,
             "situacao": situacao, "ruido": ruido}
    destino = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e2_correspondencia_ruido.json")
    destino.write_text(json.dumps(saida, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos.append(destino)

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK\n")
    for k, c in criterios.items():
        print(f"[{'OK' if c['satisfeito'] else 'NÃO'}] {k}: {c['descricao']}")
        print("      " + json.dumps(c["evidencia"], ensure_ascii=False, default=float))
    print(f"\nSITUAÇÃO: {situacao}")
    print("\nRuído:\n" + json.dumps(ruido, indent=2, ensure_ascii=False, default=float))
    print("\nSNR por oitava:\n" + tabelas.para_markdown(df_snr))
    print("\nSegmentos:\n" + tabelas.para_markdown(df_seg))
    print("\nArquivos gerados:")
    for q in arquivos:
        print("  ", q.relative_to(config.RAIZ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
