"""Etapa 2 — Análise espectral e comparação com a literatura (PROMPT 2.2; 0,5 ponto).

Fluxo:
  1. Confere a integridade dos originais.
  2. Remove o nível DC de cada sinal.
  3. Espectro de amplitude global por FFT (sinal inteiro, Hann).
  4. DEP e amplitude média por Welch (Hann, 50 %), com IC de 95 %.
  5. Espectrogramas (STFT).
  6. Picos predominantes: frequência, amplitude, nota mais próxima, relações
     harmônicas e enquadramento nas faixas da literatura.
  7. Energia por faixa de oitava e energia acumulada.
  8. Grava tabelas (CSV), dados (JSON/.npz), figuras e parâmetros.

Classes dos resultados: faixas dos instrumentos = LITERATURA; frequências das
notas em Hz = CALCULADO (temperamento igual, A4 = 440 Hz [ISO 16]);
picos, amplitudes e energias = EXPERIMENTAL.

Não decide filtros: as regiões espectrais servem de dado para a Fase 3.
Uso:  .venv/Scripts/python.exe codigo/etapas/e2_analise_espectral.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pds import config, espectro, graficos, io_audio, tabelas  # noqa: E402

# ---------------------------------------------------------------------------
# Parâmetros de análise e justificativas (gravados em dados/parametros/)
# ---------------------------------------------------------------------------
PARAMETROS = {
    "janela": {
        "valor": "hann",
        "justificativa": "Lóbulos laterais baixos e decaimento rápido reduzem o vazamento "
                         "espectral entre componentes próximas [Harris, 1978].",
    },
    "welch_nperseg": {
        "valor": 32768,
        "justificativa": "df = fs/L = 1,465 Hz (segmento de 0,683 s). A incerteza de +/- df/2 "
                         "é menor que meio semitom (2,9 %) para f > 25 Hz, abaixo da nota "
                         "mais grave da tuba na literatura (D1 = 36,7 Hz).",
    },
    "welch_sobreposicao": {
        "valor": 0.5,
        "justificativa": "Valor usual com Hann; aumenta o número de médias sem correlação "
                         "excessiva entre segmentos [Welch, 1967].",
    },
    "stft_nperseg": {
        "valor": 4096,
        "justificativa": "Compromisso tempo-frequência para notas musicais: 85,3 ms por quadro "
                         "e df = 11,7 Hz.",
    },
    "stft_sobreposicao": {"valor": 0.75, "justificativa": "Suaviza a evolução temporal."},
    "picos_proeminencia_db": {
        "valor": 10.0,
        "justificativa": "Pico pelo menos 10 dB (10x em potência) acima do entorno: "
                         "componente claramente tonal.",
    },
    "picos_faixa_dinamica_db": {
        "valor": 60.0,
        "justificativa": "Considera componentes até 60 dB abaixo da maior (1/1000 em "
                         "amplitude), cobrindo harmônicos fracos relevantes.",
    },
    "picos_fmin_hz": {"valor": 20.0, "justificativa": "Limite inferior usual da audição."},
    "harmonicos_tolerancia_rel": {
        "valor": 0.015,
        "justificativa": "+/- 1,5 % (~ +/- 26 cents): menor que a distância a um semitom "
                         "vizinho (5,9 %) e compatível com df/2 e pequenos desvios de afinação.",
    },
    "harmonicos_n_max": {
        "valor": 10,
        "justificativa": "Limita relações espúrias: quanto maior n, maior a chance de "
                         "coincidência numérica entre frequências não relacionadas.",
    },
    "la4_hz": {"valor": 440.0, "justificativa": "Frequência-padrão de afinação [ISO 16:1975]."},
}

# Faixas de execução da literatura (notas). Hz calculados por espectro.frequencia_nota.
LITERATURA = [
    {"instrumento": "Tuba (baixo/contrabaixo)", "descricao": "Extensão (não transpositora)",
     "nota_inf": "D1", "nota_sup": "G4", "fonte": "VSL-tuba"},
    {"instrumento": "Tuba (baixo/contrabaixo)", "descricao": "Notas pedais",
     "nota_inf": "Gb0", "nota_sup": "F1", "fonte": "VSL-tuba"},
    {"instrumento": "Flautim em Dó", "descricao": "Extensão (soa uma oitava acima do escrito)",
     "nota_inf": "D5", "nota_sup": "C8", "fonte": "VSL-flautim; OSU-flautim"},
    {"instrumento": "Flautim", "descricao": "Extensão",
     "nota_inf": "D5", "nota_sup": "Bb7", "fonte": "HyperPhysics-flautim"},
]


def faixa_hz(nota_inf: str, nota_sup: str) -> tuple[float, float]:
    la4 = PARAMETROS["la4_hz"]["valor"]
    return espectro.frequencia_nota(nota_inf, la4), espectro.frequencia_nota(nota_sup, la4)


def classificar_regiao(f: float) -> str:
    """Enquadra a frequência nas faixas FUNDAMENTAIS da literatura.

    Um pico fora das faixas fundamentais só pode ser harmônico; um pico dentro
    de uma faixa pode ser fundamental OU harmônico (decisão não automática).
    Os limites são alargados pela mesma tolerância relativa usada nas relações
    harmônicas (resolução df/2 e pequenos desvios de afinação): ex., 392,58 Hz
    medido corresponde a G4 = 392,00 Hz (+2,6 cents) e pertence à faixa da tuba.
    """
    tol = PARAMETROS["harmonicos_tolerancia_rel"]["valor"]
    t_inf, t_sup = faixa_hz("D1", "G4")
    p_inf, p_sup = faixa_hz("D5", "C8")
    if t_inf * (1 - tol) <= f <= t_sup * (1 + tol):
        return "faixa fundamental da tuba"
    if p_inf * (1 - tol) <= f <= p_sup * (1 + tol):
        return "faixa fundamental do flautim"
    return "fora das faixas fundamentais (só harmônico)"


def tabela_picos(f, amp_db, idx, prom, f_outro_idx, df) -> pd.DataFrame:
    """Picos de um sinal com nota, região, relações harmônicas e presença no outro sinal."""
    freqs = f[idx]
    rel = espectro.relacoes_harmonicas(freqs, PARAMETROS["harmonicos_tolerancia_rel"]["valor"],
                                       PARAMETROS["harmonicos_n_max"]["valor"])
    linhas = []
    for i, k in enumerate(idx):
        nota = espectro.nota_mais_proxima(f[k], PARAMETROS["la4_hz"]["valor"])
        linhas.append({
            "f_hz": round(float(f[k]), 2),
            "amplitude_dbfs": round(float(amp_db[k]), 2),
            "proeminencia_db": round(float(prom[i]), 1),
            "nota_proxima": nota["nota"],
            "f_nota_hz": round(nota["f_nota_hz"], 2),
            "desvio_cents": round(nota["desvio_cents"], 1),
            "regiao_literatura": classificar_regiao(float(f[k])),
            "possivel_harmonico_de": "; ".join(f"{n}x{fj:.2f}" for n, fj in rel[i]) or "—",
            "presente_no_outro_sinal": bool(np.any(np.abs(f_outro_idx - f[k]) <= df + 1e-9)),
        })
    return pd.DataFrame(linhas)


def main() -> int:
    print("== Etapa 2: análise espectral ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")

    p = {k: v["valor"] for k, v in PARAMETROS.items()}
    sinais = {}
    for chave in config.SINAIS:
        fs, xi = io_audio.ler_wav(config.caminho_original(chave))
        sinais[chave] = {"fs": fs, "x": espectro.remover_dc(io_audio.para_ponto_flutuante(xi))}
    fs = sinais["sinal1"]["fs"]
    n = sinais["sinal1"]["x"].size

    # --- FFT global, Welch e espectrograma ---------------------------------
    res = {}
    for chave, d in sinais.items():
        f_fft, a_fft = espectro.espectro_amplitude_fft(d["x"], fs, p["janela"])
        f_w, dep = espectro.dep_welch(d["x"], fs, p["welch_nperseg"], p["welch_sobreposicao"], p["janela"])
        _, amp = espectro.amplitude_welch(d["x"], fs, p["welch_nperseg"], p["welch_sobreposicao"], p["janela"])
        f_s, t_s, s_s = espectro.espectrograma(d["x"], fs, p["stft_nperseg"], p["stft_sobreposicao"], p["janela"])
        amp_db = 20 * np.log10(np.maximum(amp, 1e-12))
        idx = espectro.detectar_picos(f_w, amp_db, p["picos_proeminencia_db"],
                                      p["picos_faixa_dinamica_db"], p["picos_fmin_hz"])
        res[chave] = {"f_fft": f_fft, "a_fft": a_fft, "f_w": f_w, "dep": dep, "amp_db": amp_db,
                      "idx": idx, "prom": espectro.proeminencias(amp_db, idx),
                      "stft": (f_s, t_s, s_s)}

    df_w = res["sinal1"]["f_w"][1] - res["sinal1"]["f_w"][0]
    nu = espectro.graus_liberdade_welch(n, p["welch_nperseg"], p["welch_sobreposicao"], p["janela"])
    ic_inf, ic_sup = espectro.intervalo_confianca_dep(nu, 0.95)

    # --- Tabelas -------------------------------------------------------------
    tabs = {}
    for chave, outro in (("sinal1", "sinal2"), ("sinal2", "sinal1")):
        r, o = res[chave], res[outro]
        tabs[chave] = tabela_picos(r["f_w"], r["amp_db"], r["idx"], r["prom"],
                                   o["f_w"][o["idx"]], df_w)
    csv_p1 = tabelas.salvar_tabela_csv(tabs["sinal1"], "tab_e2_picos_sinal1")
    csv_p2 = tabelas.salvar_tabela_csv(tabs["sinal2"], "tab_e2_picos_sinal2")

    lit = []
    for item in LITERATURA:
        fi, fsup = faixa_hz(item["nota_inf"], item["nota_sup"])
        lit.append({**item, "f_inf_hz_calc": round(fi, 2), "f_sup_hz_calc": round(fsup, 2)})
    df_lit = pd.DataFrame(lit)
    csv_lit = tabelas.salvar_tabela_csv(df_lit, "tab_e2_literatura")

    # Comparação literatura x experimento (por região)
    t1 = tabs["sinal1"]
    comp = []
    for regiao in ("faixa fundamental da tuba", "faixa fundamental do flautim",
                   "fora das faixas fundamentais (só harmônico)"):
        sel = t1[t1["regiao_literatura"] == regiao]
        if len(sel):
            forte = sel.loc[sel["amplitude_dbfs"].idxmax()]
            comp.append({"regiao": regiao, "n_picos": len(sel),
                         "f_min_hz": sel["f_hz"].min(), "f_max_hz": sel["f_hz"].max(),
                         "pico_mais_forte_hz": forte["f_hz"],
                         "amplitude_mais_forte_dbfs": forte["amplitude_dbfs"]})
    df_comp = pd.DataFrame(comp)
    csv_comp = tabelas.salvar_tabela_csv(df_comp, "tab_e2_comparacao_literatura")

    # Oitavas com frequência central na faixa audível (fc >= 20 Hz)
    faixas = [b for b in espectro.faixas_oitava(20.0, fs / 2) if b[1] >= 20.0]
    linhas_e = []
    for fi, fc, fsup in faixas:
        e1 = espectro.energia_faixa(res["sinal1"]["f_w"], res["sinal1"]["dep"], fi, fsup)
        e2 = espectro.energia_faixa(res["sinal2"]["f_w"], res["sinal2"]["dep"], fi, fsup)
        linhas_e.append({"f_inf_hz": round(fi, 1), "f_central_hz": round(fc, 1), "f_sup_hz": round(fsup, 1),
                         "potencia_sinal1_db": round(10 * np.log10(max(e1, 1e-30)), 2),
                         "potencia_sinal2_db": round(10 * np.log10(max(e2, 1e-30)), 2)})
    df_e = pd.DataFrame(linhas_e)
    csv_e = tabelas.salvar_tabela_csv(df_e, "tab_e2_energia_oitavas")

    acum = {k: espectro.frequencias_energia_acumulada(res[k]["f_w"], res[k]["dep"],
                                                      [0.9, 0.99, 0.999, 0.9999])
            for k in sinais}

    # --- Figuras -------------------------------------------------------------
    import matplotlib.pyplot as plt
    graficos.configurar_estilo_ieee()
    t_inf, t_sup = faixa_hz("D1", "G4")
    p_inf, p_sup = faixa_hz("D5", "C8")

    # Figura: espectro de amplitude global (FFT)
    fig, eixos = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(graficos.LARGURA_COLUNA_IN, 3.0))
    for eixo, (letra, chave) in zip(eixos, zip("ab", sinais)):
        r = res[chave]
        eixo.plot(r["f_fft"][1:], 20 * np.log10(np.maximum(r["a_fft"][1:], 1e-12)),
                  color="black", rasterized=True)
        eixo.set_title(f"({letra}) {config.SINAIS[chave]['rotulo']}", loc="left")
        eixo.set_ylabel("Amplitude (dBFS)")
        eixo.set_ylim(-160, -20)
        graficos.eixo_frequencia_log(eixo, 20, fs / 2)
    eixos[-1].set_xlabel("Frequência (Hz)")
    fig.tight_layout()
    figs = graficos.salvar_figura(fig, "fig_e2_espectro_fft")

    # Figura: DEP de Welch dos dois sinais, com faixas da literatura
    fig, eixo = plt.subplots(figsize=(graficos.LARGURA_COLUNA_IN, 2.2))
    eixo.axvspan(t_inf, t_sup, color="0.85", lw=0, label="Tuba (lit.)")
    eixo.axvspan(p_inf, p_sup, color="0.70", lw=0, label="Flautim (lit.)")
    eixo.plot(res["sinal1"]["f_w"][1:], 10 * np.log10(res["sinal1"]["dep"][1:]), color="black", label="Sinal 1")
    eixo.plot(res["sinal2"]["f_w"][1:], 10 * np.log10(res["sinal2"]["dep"][1:]), color="tab:red",
              lw=0.5, alpha=0.8, label="Sinal 2")
    graficos.eixo_frequencia_log(eixo, 20, fs / 2)
    eixo.set_xlabel("Frequência (Hz)")
    eixo.set_ylabel("DEP (dB re FS²/Hz)")
    eixo.set_ylim(-150, -20)
    eixo.legend(loc="lower left", ncol=2, frameon=False)
    fig.tight_layout()
    figs += graficos.salvar_figura(fig, "fig_e2_dep_welch")

    # Figura: espectrogramas
    fig, eixos = plt.subplots(2, 1, sharex=True, figsize=(graficos.LARGURA_COLUNA_IN, 3.4))
    ref = max(np.max(res[k]["stft"][2]) for k in sinais)
    for eixo, (letra, chave) in zip(eixos, zip("ab", sinais)):
        f_s, t_s, s_s = res[chave]["stft"]
        m = f_s >= 20
        im = eixo.pcolormesh(t_s, f_s[m], 10 * np.log10(np.maximum(s_s[m], 1e-20)),
                             vmin=10 * np.log10(ref) - 90, vmax=10 * np.log10(ref),
                             cmap="viridis", shading="auto", rasterized=True)
        eixo.set_title(f"({letra}) {config.SINAIS[chave]['rotulo']}", loc="left")
        graficos.eixo_frequencia_log(eixo, 20, fs / 2, vertical=True)
        eixo.set_ylabel("Frequência (Hz)")
        eixo.grid(False)
    eixos[-1].set_xlabel("Tempo (s)")
    fig.tight_layout()
    barra = fig.colorbar(im, ax=eixos, fraction=0.05, pad=0.02)
    barra.set_label("DEP (dB re FS²/Hz)")
    figs += graficos.salvar_figura(fig, "fig_e2_espectrogramas")

    # --- Dados e parâmetros --------------------------------------------------
    config.DIR_PARAMETROS.mkdir(parents=True, exist_ok=True)
    io_audio.garantir_caminho_gravacao(config.DIR_PARAMETROS / "e2_parametros_analise.json").write_text(
        json.dumps(PARAMETROS, indent=2, ensure_ascii=False), encoding="utf-8")
    config.DIR_INTERMEDIARIOS.mkdir(parents=True, exist_ok=True)
    np.savez(io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e2_dep_welch.npz"),
             f=res["sinal1"]["f_w"], dep_sinal1=res["sinal1"]["dep"], dep_sinal2=res["sinal2"]["dep"])
    resumo = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "fs_hz": fs, "amostras": n,
        "fft_global_df_hz": fs / n,
        "welch": {"df_hz": df_w, "segmentos": espectro.numero_segmentos_welch(n, p["welch_nperseg"]),
                  "graus_liberdade": nu,
                  "ic95_db": [10 * np.log10(ic_inf), 10 * np.log10(ic_sup)]},
        "stft": {"df_hz": fs / p["stft_nperseg"], "dt_quadro_s": p["stft_nperseg"] / fs,
                 "passo_s": p["stft_nperseg"] * (1 - p["stft_sobreposicao"]) / fs},
        "n_picos": {k: int(res[k]["idx"].size) for k in sinais},
        "energia_acumulada_hz": acum,
        "faixas_literatura_hz": {"tuba": [t_inf, t_sup], "flautim": [p_inf, p_sup]},
    }
    destino = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e2_analise_espectral.json")
    destino.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK")

    # --- Resumo no terminal --------------------------------------------------
    print(f"\nWelch: df = {df_w:.3f} Hz; K = {resumo['welch']['segmentos']}; nu = {nu:.1f}; "
          f"IC95 = [{resumo['welch']['ic95_db'][0]:+.2f}, {resumo['welch']['ic95_db'][1]:+.2f}] dB")
    print(f"FFT global: df = {fs / n:.4f} Hz")
    print("\nLiteratura:\n" + tabelas.para_markdown(df_lit))
    print("\nPicos do Sinal 1:\n" + tabelas.para_markdown(tabs["sinal1"]))
    print("\nPicos do Sinal 2:\n" + tabelas.para_markdown(tabs["sinal2"]))
    print("\nComparação:\n" + tabelas.para_markdown(df_comp))
    print("\nEnergia por oitava:\n" + tabelas.para_markdown(df_e))
    print("\nEnergia acumulada (Hz):", json.dumps(acum, ensure_ascii=False))
    print("\nArquivos gerados:")
    for q in [csv_p1, csv_p2, csv_lit, csv_comp, csv_e, destino, *figs]:
        print("  ", q.relative_to(config.RAIZ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
