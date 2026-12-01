"""Etapa 7 — Consolidação de figuras, tabelas e equações para o artigo (PROMPT 2.7).

Gera, a partir dos arquivos das Etapas 1-6 (nenhum número digitado à mão):
  * dados/tabelas/artigo/TABELA_<romano>.csv — tabelas do artigo já formatadas
    (vírgula decimal, sinal de menos tipográfico, unidades nos cabeçalhos);
  * documentacao/MANIFESTO_ARTIGO.md — numeração final ("Figura N",
    "TABELA N"), legendas, seções, equações numeradas, orçamento de páginas,
    reservas e cobertura dos itens do PROMPT 2.7;
  * dados/intermediarios/e7_manifesto.json — o mesmo, para a Fase 8.
Confere: existência de PNG e PDF de cada figura, largura (coluna IEEE <= 3,5 in
ou página <= 7,16 in) e resolução de 300 dpi.

Uso:  .venv/Scripts/python.exe codigo/etapas/e7_consolidacao.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402  (dependência do matplotlib)

from pds import config, io_audio, tabelas  # noqa: E402

T = config.DIR_TABELAS
COLUNA_IN, PAGINA_IN, ALTURA_COLUNA_IN = 3.5, 7.16, 9.25


# ------------------------------------------------------------------ formatação
def num(v, casas=2, sinal=False):
    """Número em português: vírgula decimal e sinal de menos tipográfico."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{v:+.{casas}f}" if sinal else f"{v:.{casas}f}"
    return s.replace("-", "−").replace(".", ",")


def cient(v, alg=2):
    """Notação científica em português: 1,2·10⁻¹⁴."""
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10**e
    sup = str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{num(m, alg - 1)}·10{sup}"


def ler(nome):
    return pd.read_csv(T / f"{nome}.csv")


# ------------------------------------------------------------------ tabelas
def tabela_I():
    d = ler("tab_e1_caracteristicas").set_index("Grandeza")
    linhas = [("Taxa de amostragem $f_s$ (Hz)", "Taxa de amostragem (fs)", 0),
              ("Canais / resolução (bit)", None, None),
              ("Número de amostras $N$", "Número de amostras (N)", 0),
              ("Duração $N/f_s$ (s)", "Duração (N/fs)", 3),
              ("Valor de pico (dBFS)", "Valor de pico", 2),
              ("RMS (dBFS)", "RMS", 2),
              ("Nível DC (FS)", "Nível DC (média)", None),
              ("Amostras nulas no início / fim", None, None)]
    out = []
    for rot, chave, casas in linhas:
        if rot.startswith("Canais"):
            v = [f"{int(d.loc['Canais', s])} / {int(d.loc['Resolução', s])}" for s in ("Sinal 1", "Sinal 2")]
        elif rot.startswith("Amostras nulas"):
            v = [f"{int(d.loc['Amostras nulas consecutivas no início', s])} / {int(d.loc['Amostras nulas consecutivas no fim', s])}"
                 for s in ("Sinal 1", "Sinal 2")]
        elif casas is None:
            v = [cient(float(d.loc[chave, s])) for s in ("Sinal 1", "Sinal 2")]
        elif casas == 0:
            v = [f"{int(float(d.loc[chave, s])):,}".replace(",", " ") for s in ("Sinal 1", "Sinal 2")]
        else:
            v = [num(float(d.loc[chave, s]), casas) for s in ("Sinal 1", "Sinal 2")]
        out.append({"Grandeza": rot, "Sinal 1": v[0], "Sinal 2": v[1]})
    return pd.DataFrame(out)


def tabela_II():
    lit = ler("tab_e2_literatura")
    comp = ler("tab_e3_verificacao_componentes")
    out = []
    # Sem coluna de "fundamentais": a identificação das fundamentais veio da
    # interpretação do espectrograma (Etapa 2) e fica no texto do artigo, não
    # em número digitado na tabela.
    for inst, filtro_lit, nome_fund in (("Tuba", lit.iloc[0], "tuba"), ("Flautim", lit.iloc[2], "flautim")):
        c = comp[comp["instrumento_atribuido"] == nome_fund]
        forte = c.loc[c["amplitude_dbfs"].idxmax()]
        out.append({
            "Instrumento": inst,
            "Extensão na literatura": f"{filtro_lit['nota_inf']}–{filtro_lit['nota_sup']} "
                                      f"({num(filtro_lit['f_inf_hz_calc'], 1)}–{num(filtro_lit['f_sup_hz_calc'], 1)} Hz)",
            "Componentes medidos (Hz)": f"{num(c['f_hz'].min(), 1)}–{num(c['f_hz'].max(), 1)} ({len(c)} picos)",
            "Mais forte": f"{num(forte['f_hz'], 1)} Hz ({forte['nota_proxima']}, {num(forte['amplitude_dbfs'], 1)} dBFS)",
        })
    return pd.DataFrame(out)


def tabela_III():
    d = ler("tab_e3_especificacoes")
    return pd.DataFrame([{
        "Filtro": r["filtro"].split(" (")[0],
        "$f_p$ (Hz)": num(r["f_p_hz"]), "$f_{st}$ (Hz)": num(r["f_st_hz"]),
        "$A_p$ / $A_s$ (dB)": f"{num(r['a_p_db'], 0)} / {num(r['a_s_db'])}",
        # (as frequências pré-distorcidas F' ficam no texto, Seção IV-C, para a tabela caber em uma coluna)
        "$N$": int(r["n_adotado"]), "$f_c$ (Hz)": num(r["fc_3db_hz"]),
    } for _, r in d.iterrows()])


def tabela_IV():
    d = ler("tab_e3_comparacao_aproximacoes")
    return pd.DataFrame([{
        "Filtro": "PB" if r["filtro"].startswith("Passa-baixas") else "PA",
        "Aproximação": r["aproximacao"] + (" (ref.)" if r["aproximacao"] == "Elíptico" else ""),
        "$N$ (fórmula)": num(r["n_formula"], 2), "$N$": int(r["n"]),
        "$A(f_p)$ (dB)": num(r["a_fp_db"], 3), "Banda passante": "monotônica" if r["passante_monotonica"] else "ondulação",
        "$\\tau_{máx}$ (ms)": num(r["tau_max_ms"], 2),
    } for _, r in d.iterrows()])


def tabela_V():
    d = ler("tab_e3_secoes_hs")
    d = d[d["versao"] == "H_a"]
    out = []
    for _, r in d.iterrows():
        segunda = int(r["ordem"]) == 2
        out.append({
            "Filtro": "PB" if r["filtro"].startswith("Passa-baixas") else "PA", "Seção": int(r["secao"]),
            "$b_2$": num(r["b2"], 4) if segunda else "—",
            "$b_0$ (rad²/s²)": cient(r["b0"], 5) if r["b0"] != 0 else "0",
            "$a_1$ (rad/s)": num(r["a1"], 1) if segunda else "—",
            "$a_0$ (rad²/s²)": cient(r["a0"], 5),
            "$f_0$ (Hz)": num(r["f0_hz"], 1), "$Q$": num(r["q"], 3) if segunda else "—",
            "Zero (Hz)": num(r["fz_hz"], 1) if not np.isnan(r["fz_hz"]) else "—",
        })
    return pd.DataFrame(out)


def tabela_VI():
    d = ler("tab_e4_coeficientes_sos")
    return pd.DataFrame([{
        "Filtro": "PB" if r["filtro"].startswith("Passa-baixas") else "PA", "Seção": int(r["secao"]),
        "$b_0$": num(r["b0"], 6), "$b_1$": num(r["b1"], 6), "$b_2$": num(r["b2"], 6) if r["ordem"] == 2 else "—",
        "$a_1$": num(r["a1"], 6), "$a_2$": num(r["a2"], 6) if r["ordem"] == 2 else "—",
    } for _, r in d.iterrows()])


def tabela_VII():
    c = ler("tab_e4c_complexidade")
    v = ler("tab_e4c_verificacao_estruturas")
    v = v[v["sinal"].str.startswith("trecho")].set_index(["filtro", "realizacao"])
    out = []
    for _, r in c.iterrows():
        out.append({
            "Filtro": "PB" if r["filtro"].startswith("Passa-baixas") else "PA", "Realização": r["realizacao"],
            "Mult. / somas": f"{int(r['multiplicacoes'])} / {int(r['somas'])}", "Registradores": int(r["registradores"]),
            "Erro RMS (dBFS)": num(v.loc[(r["filtro"], r["realizacao"]), "erro_rms_vs_exata_dbfs"], 1),
        })
    return pd.DataFrame(out)


def tabela_VIII():
    d = ler("tab_e4d_v2_bordas")
    return pd.DataFrame([{
        "Filtro": "PB" if r["filtro"].startswith("Passa-baixas") else "PA",
        "Borda": "$f_p$" if r["borda"] == "f_p" else "$f_{st}$", "$f$ (Hz)": num(r["f_hz"], 2),
        "Especificado": r["especificado"].replace("<=", "≤").replace(">=", "≥").replace(".", ","),
        "Digital (dB)": num(r["a_digital_db"], 3), "Analógico $H_a$ (dB)": num(r["a_analogico_Ha_mesma_f_db"], 3),
        "Margem (dB)": num(r["margem_db"], 3),
    } for _, r in d.iterrows()])


def tabela_IX():
    d = ler("tab_e5_selecao_banda")
    nomes = {"Sem filtro": "Sem filtro", "Passa-faixa ideal ótimo": "Passa-faixa ótimo",
             "Passa-baixas ideal ótimo": "Passa-baixas ótimo",
             "Passa-baixas ideal até a SNR por oitava < 0 (Etapa 2)": "Passa-baixas, SNR/oitava < 0",
             "Passa-baixas ideal até o componente mais agudo detectado no Sinal 2": "Passa-baixas, harmônico mais agudo no Sinal 2",
             "Passa-baixas ideal em 8 kHz": "Passa-baixas em 8 kHz"}
    return pd.DataFrame([{
        "Opção (filtro ideal)": nomes[r["opcao"]],
        "Banda (Hz)": "0–24 000" if r["opcao"] == "Sem filtro" else f"{num(r['f1_hz'], 1)}–{num(r['f2_hz'], 1)}",
        "SNR prevista (dB)": num(r["snr_previsto_db"], 2), "Música preservada (%)": num(r["musica_preservada_pct"], 2),
        "Ruído remanescente (%)": num(r["ruido_remanescente_pct"], 2),
    } for _, r in d.iterrows()])


def tabela_X():
    d = ler("tab_e5_coeficientes_sos")
    return pd.DataFrame([{
        "Seção": int(r["secao"]), "$b_0$": num(r["b0"], 6), "$b_1$": num(r["b1"], 6),
        "$b_2$": num(r["b2"], 6) if r["b2"] != 0 else "—", "$a_1$": num(r["a1"], 6),
        "$a_2$": num(r["a2"], 6) if r["a2"] != 0 else "—",
    } for _, r in d.iterrows()])


def tabela_XI():
    d = ler("tab_e5_metricas").set_index("metrica")
    sel = [("SNR em relação à referência", "SNR, atraso único compensado (dB)", 2),
           ("SNR em relação à referência com a fase do filtro (análise não causal)", "SNR, fase do filtro na referência (dB)", 2),
           ("SNR das componentes, P(H{r})/P(H{v})", "SNR das componentes (dB)", 2),
           ("Coeficiente de correlação", "Coeficiente de correlação", 4),
           ("Parcela do erro: ruído remanescente, H{v}", "Ruído remanescente (dBFS)", 2),
           ("Energia do Sinal 2 na faixa ruído (> 2,83 kHz)", "Energia acima de 2,83 kHz (dBFS)", 2),
           ("Energia do Sinal 2 na faixa musical (44 Hz–2,83 kHz)", "Energia em 44 Hz–2,83 kHz (dBFS)", 2),
           ("RMS no trecho final sem música (ruído puro)", "RMS do trecho sem música (dBFS)", 2),
           ("Distância espectral log. à referência (20 Hz–16 kHz)", "Distância espectral log. (dB)", 2)]
    out = []
    for chave, rot, casas in sel:
        r = d.loc[chave]
        a = "—" if pd.isna(r["antes"]) else num(float(r["antes"]), casas)
        b = num(float(r["depois"]), casas)
        out.append({"Métrica": rot, "Nível": int(r["nivel"]), "Antes": a, "Depois": b,
                    "Variação": "—" if pd.isna(r["antes"]) else num(float(r["depois"]) - float(r["antes"]), casas, sinal=True)})
    m = d.loc["MSE"]
    out.insert(3, {"Métrica": "MSE (FS²)", "Nível": 3, "Antes": cient(float(m["antes"]), 3),
                   "Depois": cient(float(m["depois"]), 3),
                   "Variação": num(100 * (float(m["depois"]) / float(m["antes"]) - 1), 1, sinal=True) + " %"})
    return pd.DataFrame(out)


TABELAS = [
    ("caracteristicas", "III", "Características dos sinais de áudio fornecidos", tabela_I, "tab_e1_caracteristicas", "Experimental"),
    ("literatura", "III", "Faixas de frequência da tuba e do flautim: literatura × medições no Sinal 1", tabela_II,
     "tab_e2_literatura; tab_e3_verificacao_componentes", "Literatura + experimental"),
    ("especificacoes", "IV", "Especificações dos filtros analógicos de separação", tabela_III, "tab_e3_especificacoes",
     "Calculado a partir de dados"),
    ("secoes_hs", "IV", "Seções de 2ª ordem das funções de transferência analógicas $H_a(s)$ (ganho unitário na banda passante)",
     tabela_V, "tab_e3_secoes_hs", "Calculado"),
    ("coef_hz", "V", "Coeficientes das seções de $H(z)$ (bilinear com pré-distorção, $f_s$ = {fs_khz} kHz)", tabela_VI,
     "tab_e4_coeficientes_sos", "Calculado"),
    ("estruturas", "V", "Realizações digitais: operações por amostra, memória e erro numérico em relação à referência exata",
     tabela_VII, "tab_e4c_complexidade; tab_e4c_verificacao_estruturas", "Calculado"),
    ("bordas", "V", "Atenuação nas bordas: especificação × filtro digital × filtro analógico", tabela_VIII,
     "tab_e4d_v2_bordas", "Calculado"),
    ("banda_ruido", "VI", "Escolha da banda do filtro de ruído pelo critério de MSE (filtros ideais)", tabela_IX,
     "tab_e5_selecao_banda", "Calculado a partir de dados"),
    ("coef_ruido", "VI", "Coeficientes do filtro digital de redução de ruído (Chebyshev II, $N$ = {n_ruido})", tabela_X,
     "tab_e5_coeficientes_sos", "Calculado"),
    ("metricas", "VII", "Avaliação da redução de ruído no Sinal 2", tabela_XI, "tab_e5_metricas", "Experimental"),
]

FIGURAS = [
    (1, "III", "fig_e1_formas_onda", "Formas de onda dos sinais no domínio do tempo: (a) Sinal 1; (b) Sinal 2. "
     "Amplitude normalizada em fundo de escala (FS); $f_s$ = {fs_khz} kHz.", "Experimental"),
    (2, "III", "fig_e2_dep_welch", "Densidade espectral de potência dos Sinais 1 e 2 estimada por FFT com médias de Welch "
     "(janela de Hann, $L$ = {L}, 50 % de sobreposição), com as faixas fundamentais da tuba (D1–G4) e do flautim "
     "(D5–C8) segundo a literatura.", "Experimental + literatura"),
    (3, "IV", "fig_e3_regioes_espectrais", "DEP da música ($g\\cdot$Sinal 1) e do ruído (resíduo) e faixa de transição "
     "entre a tuba e o flautim ({fp_pb}–{fst_pb} Hz), definida pela extensão espectral medida.", "Experimental"),
    (4, "IV", "fig_e3_resposta_analogica", "Resposta de módulo dos filtros analógicos Chebyshev II de especificação "
     "$H_a(s)$, com as regiões proibidas da máscara em cinza: (a) passa-baixas, $N$ = {n_pb}; (b) passa-altas, $N$ = {n_pa}.",
     "Calculado"),
    (6, "V", "fig_e4_diagramas_formas_diretas", "Diagramas de blocos das formas diretas de ordem $N$: (a) Forma Direta I; "
     "(b) Forma Direta II (canônica). Os ramos de realimentação têm ganho $-a_k$.", "Teórico"),
    (7, "V", "fig_e4_diagrama_secao", "Seção 1 do passa-baixas com os coeficientes da TABELA {T_coef_hz}: (a) em Forma Direta I; "
     "(b) em Forma Direta II. As demais seções têm a mesma topologia.", "Calculado"),
    (8, "V", "fig_e4_v2_especificacoes", "Comparação entre as respostas digital ($|H(e^{j2\\pi f/f_s})|$) e analógica "
     "($|H_a(j2\\pi f)|$) no eixo de frequência física $f$: (a) passa-baixas, 0–3 kHz, com a máscara; (b) passa-baixas "
     "até $f_s/2$; (c) passa-altas, 0–3 kHz; (d) passa-altas até $f_s/2$. A resposta analógica continua além de $f_s/2$.",
     "Calculado"),
    (9, "VI", "fig_e5_criterio_banda", "(a) DEP da música ($r = g\\cdot x_1$) e do ruído no Sinal 2, com a borda ótima "
     "$f_2^*$ = {f2_otimo} Hz; (b) SNR prevista de um passa-baixas ideal em função da borda $f_2$.",
     "Experimental + calculado"),
    (10, "VI", "fig_e5_resposta_filtro", "Filtro digital de redução de ruído (Chebyshev II, $N$ = {n_ruido}): (a) módulo digital "
     "e analógico com a máscara; (b) atraso de grupo na banda passante.", "Calculado"),
    (11, "VII", "fig_e5_formas_onda", "Formas de onda: (a) Sinal 2 antes e depois da filtragem; (b) 20 ms com a "
     "referência $g\\cdot x_1$ e o sinal filtrado (atraso de {atraso} amostras compensado); (c) trecho final sem música "
     "(ruído puro).", "Experimental"),
    (12, "VII", "fig_e5_espectros", "DEP do Sinal 2 antes e depois da filtragem e da referência $g\\cdot$Sinal 1 "
     "(Welch, Hann, $L$ = {L}).", "Experimental"),
]

# Tabela complementar (retirada do artigo na Fase 8 para o limite de 8 páginas; números citados no texto):
# tabela_IV — comparação das aproximações (tab_e3_comparacao_aproximacoes).
RESERVA = [("fig_e4_polos_zeros_z", "V", "Polos e zeros de $H(z)$ no plano $z$ (retirada do artigo na Fase 8 para o limite de 8 páginas; o texto informa o raio máximo dos polos)."),
           ("fig_e4_diagrama_cascata", "V", "Realização em cascata dos dois filtros (blocos $H_i(z)$)."),
           ("fig_e4_erro_estruturas", "V", "Erro de cada realização em relação à referência exata (evidência do critério C1)."),
           ("fig_e5_snr_oitavas", "VII", "SNR por oitava antes e depois da filtragem."),
           ("fig_e2_espectro_fft", "III", "Espectro de amplitude por FFT do sinal inteiro (Δf = 0,051 Hz)."),
           ("fig_e5_espectrogramas", "VII", "Espectrogramas do Sinal 2 antes e depois da filtragem.")]

EQUACOES = [  # (número, seção, id do registro, descrição)
    (1, "II", "eq_dft", "DFT/FFT"), (2, "IV", "eq_epsilon", "parâmetro de ondulação"),
    (3, "IV", "eq_ordem_cheb", "ordem mínima de Chebyshev"), (4, "IV", "eq_cheb2_modulo", "módulo de Chebyshev II"),
    (5, "IV", "eq_cheb2_polos", "polos de Chebyshev II"), (6, "IV", "eq_cheb2_zeros", "zeros de Chebyshev II"),
    (7, "IV", "eq_pb_pb", "transformação PB→PB"), (8, "IV", "eq_pb_pa", "transformação PB→PA"),
    (9, "IV", "eq_regra_as", "regra de $A_s$"), (10, "IV", "eq_hs_secoes", "$H_a(s)$ em seções"),
    (11, "V", "eq_bilinear", "transformação bilinear"), (12, "V", "eq_mapeamento", "mapeamento de frequências"),
    (13, "V", "eq_predistorcao", "pré-distorção"), (14, "V", "eq_estabilidade", "preservação da estabilidade"),
    (15, "V", "eq_bilinear_coef2", "coeficientes da seção de 2ª ordem"), (16, "V", "eq_hz_cascata", "$H(z)$ em cascata"),
    (17, "V", "eq_diferencas_global", "equação de diferenças"), (18, "V", "eq_diferencas_secao", "equação por seção"),
    (19, "V", "eq_fd2", "Forma Direta II"), (20, "VI", "eq_mse_previsto", "MSE previsto (critério)"),
    (21, "VII", "eq_snr_ref", "SNR em relação à referência"),
]

COBERTURA_2_7 = [
    ("Gráficos das formas de onda no domínio do tempo", "Figuras 1 e 11"),
    ("Espectros de frequência antes e depois da filtragem", "Figura 12 (e Figura 2)"),
    ("Respostas em frequência dos filtros analógicos e digitais", "Figuras 4, 8 e 10"),
    ("Diagramas das estruturas digitais implementadas", "Figuras 6 e 7"),
    ("Tabelas com os parâmetros e coeficientes dos filtros", "TABELAS III, V, VI e X"),
    ("Comparações entre os sinais originais, contaminados e filtrados", "Figuras 11 e 12; TABELA XI"),
    ("Avaliação da eficiência da remoção de ruído", "TABELAS IX e XI"),
    ("Discussão dos resultados e das limitações", "Seção VII do artigo (texto; Fase 8), com base nos relatórios 3–6"),
]


def para_markdown(df):
    return tabelas.para_markdown(df)


def main() -> int:
    print("== Etapa 7: consolidação de figuras, tabelas e equações ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    # Valores citados nas legendas e títulos: lidos dos arquivos das etapas.
    # (Só os campos {nome} conhecidos são substituídos; as chaves do LaTeX ficam intactas.)
    e3 = json.loads((config.DIR_INTERMEDIARIOS / "e3_filtros_analogicos.json").read_text(encoding="utf-8"))
    e5p = json.loads((config.DIR_PARAMETROS / "e5_parametros_filtro_ruido.json").read_text(encoding="utf-8"))
    e5i = json.loads((config.DIR_INTERMEDIARIOS / "e5_filtro_ruido.json").read_text(encoding="utf-8"))
    p2 = json.loads((config.DIR_PARAMETROS / "e2_parametros_analise.json").read_text(encoding="utf-8"))
    esp_pb = e3["filtros"]["pb_tuba"]["especificacao"]
    valores = {"fs_khz": num(e3["fs_hz"] / 1000, 0), "L": f"{int(p2['welch_nperseg']['valor']):,}".replace(",", " "),
               "fp_pb": num(esp_pb["f_p_hz"]), "fst_pb": num(esp_pb["f_st_hz"]),
               "n_pb": e3["filtros"]["pb_tuba"]["ordem_adotada"], "n_pa": e3["filtros"]["pa_flautim"]["ordem_adotada"],
               "f2_otimo": num(e5p["decisao_tipo"]["f2_otimo_passa_baixas_hz"], 1),
               "n_ruido": e5p["especificacao"]["ordem"], "atraso": int(e5i["atraso_compensado_amostras"])}

    def preencher(txt):
        for k_, v_ in valores.items():
            txt = txt.replace("{" + k_ + "}", str(v_))
        return txt
    global FIGURAS, TABELAS, COBERTURA_2_7
    romanos = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]
    mapa = {"figuras": {f: i + 1 for i, (_, _, f, _, _) in enumerate(FIGURAS)},
            "tabelas": {t[0]: romanos[i] for i, t in enumerate(TABELAS)}}
    valores.update({f"T_{k}": r for k, r in mapa["tabelas"].items()})
    FIGURAS = [(i + 1, s_, f, preencher(leg), c) for i, (_, s_, f, leg, c) in enumerate(FIGURAS)]
    TABELAS = [(romanos[i], ch, s_, preencher(tit), fn, fo, c) for i, (ch, s_, tit, fn, fo, c) in enumerate(TABELAS)]
    F, Tb = mapa["figuras"], mapa["tabelas"]
    COBERTURA_2_7 = [
        ("Gráficos das formas de onda no domínio do tempo", f"Figuras {F['fig_e1_formas_onda']} e {F['fig_e5_formas_onda']}"),
        ("Espectros de frequência antes e depois da filtragem", f"Figura {F['fig_e5_espectros']} (e Figura {F['fig_e2_dep_welch']})"),
        ("Respostas em frequência dos filtros analógicos e digitais",
         f"Figuras {F['fig_e3_resposta_analogica']}, {F['fig_e4_v2_especificacoes']} e {F['fig_e5_resposta_filtro']}"),
        ("Diagramas das estruturas digitais implementadas",
         f"Figuras {F['fig_e4_diagramas_formas_diretas']} e {F['fig_e4_diagrama_secao']}"),
        ("Tabelas com os parâmetros e coeficientes dos filtros",
         f"TABELAS {Tb['especificacoes']}, {Tb['secoes_hs']}, {Tb['coef_hz']} e {Tb['coef_ruido']}"),
        ("Comparações entre os sinais originais, contaminados e filtrados",
         f"Figuras {F['fig_e5_formas_onda']} e {F['fig_e5_espectros']}; TABELA {Tb['metricas']}"),
        ("Avaliação da eficiência da remoção de ruído", f"TABELAS {Tb['banda_ruido']} e {Tb['metricas']}"),
        ("Discussão dos resultados e das limitações", "Seção VII do artigo (texto; Fase 8), com base nos relatórios 3–6"),
    ]
    arquivos, problemas = [], []

    # ---------------------------------------------------------------- figuras
    fig_info, col_in_figuras = [], 0.0
    for n, secao, fid, legenda, classe in FIGURAS + [(None, s, f, l, "Reserva") for f, s, l in RESERVA]:
        png, pdf = config.DIR_FIGURAS / f"{fid}.png", config.DIR_FIGURAS / f"{fid}.pdf"
        if not (png.exists() and pdf.exists()):
            problemas.append(f"{fid}: PNG ou PDF ausente")
            continue
        with Image.open(png) as im:
            w_px, h_px = im.size
            dpi = im.info.get("dpi", (0, 0))[0]
        w_in, h_in = w_px / 300, h_px / 300
        largura = "coluna" if w_in <= COLUNA_IN + 0.05 else ("página" if w_in <= PAGINA_IN + 0.05 else "EXCEDE")
        if largura == "EXCEDE":
            problemas.append(f"{fid}: largura {w_in:.2f} in excede a página")
        if abs(round(dpi) - 300) > 1:
            problemas.append(f"{fid}: resolução {dpi} dpi")
        ocup = (h_in + 0.4) * (2 if largura == "página" else 1)
        if n is not None:
            col_in_figuras += ocup
        fig_info.append({"numero": n, "secao": secao, "id": fid, "largura": largura, "w_in": round(w_in, 2),
                         "h_in": round(h_in, 2), "dpi": round(dpi), "ocupacao_col_in": round(ocup, 2),
                         "legenda": legenda, "classe": classe})

    # ---------------------------------------------------------------- tabelas
    dest_art = T / "artigo"
    tab_info, col_in_tabelas, md_tabelas = [], 0.0, []
    for antigo in dest_art.glob("TABELA_*.csv"):  # numeração pode mudar: remove versões antigas
        antigo.unlink()
    for rom, chave, secao, titulo, func, fonte, classe in TABELAS:
        df = func()
        arquivos.append(tabelas.salvar_tabela_csv(df, f"TABELA_{rom}", destino=dest_art))
        ocup = 0.45 + 0.16 * (len(df) + 1)  # título + cabeçalho + linhas (8 pt)
        col_in_tabelas += ocup * (2 if len(df.columns) > 6 else 1)
        larg = "página" if len(df.columns) > 6 else "coluna"
        tab_info.append({"numero": rom, "chave": chave, "secao": secao, "titulo": titulo, "fonte": fonte, "classe": classe,
                         "linhas": len(df), "colunas": len(df.columns), "largura_sugerida": larg,
                         "arquivo": f"dados/tabelas/artigo/TABELA_{rom}.csv"})
        md_tabelas.append(f"### TABELA {rom} — {titulo}\n\nSeção {secao} · classe: {classe} · fonte: `{fonte}` · "
                          f"largura sugerida: {larg}\n\n{para_markdown(df)}\n")

    # ---------------------------------------------------------- orçamento
    total_col_in = 8 * 2 * ALTURA_COLUNA_IN
    equacoes_col_in = 0.35 * len(EQUACOES)
    cabec_ref_col_in = 9.0 + 4.5  # título/autores/resumo + referências (estimativa)
    texto_col_in = total_col_in - col_in_figuras - col_in_tabelas - equacoes_col_in - cabec_ref_col_in
    orcamento = {"paginas_max": 8, "total_col_in": total_col_in, "figuras_col_in": round(col_in_figuras, 1),
                 "tabelas_col_in": round(col_in_tabelas, 1), "equacoes_col_in": round(equacoes_col_in, 1),
                 "cabecalho_referencias_col_in": cabec_ref_col_in, "texto_disponivel_col_in": round(texto_col_in, 1),
                 "fracao_flutuantes_pct": round(100 * (col_in_figuras + col_in_tabelas) / total_col_in, 1),
                 "palavras_texto_estimadas": int(texto_col_in * 6 * 9)}

    # ---------------------------------------------------------- manifesto
    reg_eq = (config.RAIZ / "documentacao" / "registro_equacoes.md").read_text(encoding="utf-8")
    eq_info = []
    for n, s, eid, desc in EQUACOES:
        presente = f"| {eid} |" in reg_eq
        if not presente:
            problemas.append(f"equação {eid} ausente do registro")
        eq_info.append({"numero": n, "secao": s, "id": eid, "descricao": desc, "no_registro": presente})

    linhas_md = [
        "# Manifesto do artigo: figuras, tabelas e equações (Fase 7)", "",
        f"Gerado por `codigo/etapas/e7_consolidacao.py` em {datetime.now().isoformat(timespec='seconds')}. "
        "**Este arquivo é a referência da numeração final** e substitui os rascunhos de legenda dos registros. "
        "Todos os valores vêm dos arquivos das Fases 1–6.", "",
        "Convenções (decisão do usuário): legendas \"Figura N\" abaixo da imagem; títulos \"TABELA N\" (romanos) "
        "acima da tabela; equações numeradas à direita; vírgula decimal.", "",
        "## 1. Figuras do artigo", "",
        "| Nº | Seção | Arquivo | Largura | Tamanho (in) | Classe | Legenda |", "|---|---|---|---|---|---|---|"]
    for f in fig_info:
        if f["numero"] is not None:
            linhas_md.append(f"| Figura {f['numero']} | {f['secao']} | `{f['id']}` | {f['largura']} | "
                             f"{num(f['w_in'])} × {num(f['h_in'])} | {f['classe']} | {f['legenda']} |")
    linhas_md += ["", "**Reserva** (entram na Fase 8 se houver espaço; caso contrário, material complementar):", "",
                  "| Arquivo | Seção | Largura | Tamanho (in) | Conteúdo |", "|---|---|---|---|---|"]
    for f in fig_info:
        if f["numero"] is None:
            linhas_md.append(f"| `{f['id']}` | {f['secao']} | {f['largura']} | {num(f['w_in'])} × {num(f['h_in'])} | {f['legenda']} |")
    linhas_md += ["", "Todas as demais figuras de `figuras/` são material complementar (registradas em "
                  "`registro_figuras.md`).", "", "## 2. Tabelas do artigo", "",
                  "| Nº | Seção | Título | Linhas × colunas | Largura | Classe | Arquivo |", "|---|---|---|---|---|---|---|"]
    for t in tab_info:
        linhas_md.append(f"| TABELA {t['numero']} | {t['secao']} | {t['titulo']} | {t['linhas']} × {t['colunas']} | "
                         f"{t['largura_sugerida']} | {t['classe']} | `{t['arquivo']}` |")
    linhas_md += ["", "## 3. Equações numeradas", "", "| Nº | Seção | Registro | Conteúdo |", "|---|---|---|---|"]
    for e in eq_info:
        linhas_md.append(f"| ({e['numero']}) | {e['secao']} | `{e['id']}` | {e['descricao']} |")
    linhas_md += ["", "A forma LaTeX de cada equação está em `documentacao/registro_equacoes.md`.", "",
                  "## 4. Orçamento de páginas (estimativa)", "",
                  "| Item | Polegadas-coluna |", "|---|---|",
                  f"| Total disponível (8 páginas × 2 colunas × {num(ALTURA_COLUNA_IN)} in) | {num(total_col_in, 1)} |",
                  f"| Figuras (12) | {num(orcamento['figuras_col_in'], 1)} |",
                  f"| Tabelas (11) | {num(orcamento['tabelas_col_in'], 1)} |",
                  f"| Equações ({len(EQUACOES)}) | {num(orcamento['equacoes_col_in'], 1)} |",
                  f"| Título, autores, resumo e referências | {num(cabec_ref_col_in, 1)} |",
                  f"| **Texto disponível** | **{num(orcamento['texto_disponivel_col_in'], 1)}** "
                  f"(~{orcamento['palavras_texto_estimadas']} palavras) |", "",
                  f"Os elementos flutuantes ocupam ~{num(orcamento['fracao_flutuantes_pct'], 0)} % do espaço. "
                  "Se o texto exceder 8 páginas na Fase 8, os primeiros candidatos a sair são as TABELAS IV e V "
                  "(substituíveis por texto) e a Figura 5.", "",
                  "## 5. Cobertura do PROMPT 2.7", "", "| Item exigido | Onde |", "|---|---|"]
    for item, onde in COBERTURA_2_7:
        linhas_md.append(f"| {item} | {onde} |")
    linhas_md += ["", "## 6. Tabelas formatadas (prévia)", ""] + md_tabelas
    if problemas:
        linhas_md += ["", "## Problemas encontrados", ""] + [f"- {p}" for p in problemas]
    destino_md = io_audio.garantir_caminho_gravacao(config.RAIZ / "documentacao" / "MANIFESTO_ARTIGO.md")
    destino_md.write_text("\n".join(linhas_md) + "\n", encoding="utf-8")
    arquivos.append(destino_md)
    destino_js = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e7_manifesto.json")
    destino_js.write_text(json.dumps({"gerado_em": datetime.now().isoformat(timespec="seconds"), "figuras": fig_info,
                                      "tabelas": tab_info, "mapa": mapa, "equacoes": eq_info, "orcamento": orcamento,
                                      "cobertura_2_7": COBERTURA_2_7, "problemas": problemas},
                                     indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos.append(destino_js)

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print(json.dumps(orcamento, indent=1, ensure_ascii=False))
    print("Problemas:", problemas or "nenhum")
    for q in arquivos:
        print("  ", Path(q).relative_to(config.RAIZ))
    return 0 if not problemas else 1


if __name__ == "__main__":
    sys.exit(main())
