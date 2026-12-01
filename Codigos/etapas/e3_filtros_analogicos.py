"""Etapa 3 — Decomposição dos sinais e projeto dos filtros analógicos (PROMPT 2.3).

Finalidade dos filtros (PLANEJAMENTO_FASE0.md, Seção 1.4): separar graves e
agudos, preservando as frequências de cada instrumento:
  * H_PB(s): passa-baixas que preserva a tuba e rejeita o flautim;
  * H_PA(s): passa-altas que preserva o flautim e rejeita a tuba.
O filtro de redução de ruído (PROMPT 2.5) é um projeto próprio, na Fase 5.

Fluxo:
  1. Integridade dos originais.
  2. Decomposição pela Transformada de Fourier: partição dos picos da Etapa 2
     entre tuba e flautim e energia (Parseval) da música e do ruído por região.
  3. Especificações (Fp, Fst, Ap, As) derivadas dos dados, com justificativa.
  4. Ordem mínima e H_a(s) para Butterworth, Chebyshev I e II (implementação
     própria) e elíptico (apenas ordem própria; filtro de referência scipy).
  5. Seleção da aproximação por critérios declarados.
  6. H'_a(s) pré-distorcido (bordas F' = (fs/pi) tan(pi f/fs)) para a Fase 4.
  7. Verificações: máscara nas bordas e em toda a banda; nível de cada
     componente medido após cada filtro.
  8. Tabelas, figuras, JSON.

Uso:  .venv/Scripts/python.exe codigo/etapas/e3_filtros_analogicos.py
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

from pds import analogico as an, config, espectro, graficos, io_audio, tabelas  # noqa: E402

ROTULOS = {"butterworth": "Butterworth", "chebyshev1": "Chebyshev I",
           "chebyshev2": "Chebyshev II", "eliptico": "Elíptico"}
FILTROS = {
    "pb_tuba": {"tipo": "passa-baixas", "rotulo": "Passa-baixas (tuba)", "preserva": "tuba", "rejeita": "flautim"},
    "pa_flautim": {"tipo": "passa-altas", "rotulo": "Passa-altas (flautim)", "preserva": "flautim", "rejeita": "tuba"},
}


def ler_json(caminho: Path) -> dict:
    return json.loads(caminho.read_text(encoding="utf-8"))


def potencia_por_faixa_fft(x: np.ndarray, fs: float, faixas) -> list[float]:
    """Potência média em cada faixa [f_inf, f_sup) pela FFT do sinal inteiro.

    Teorema de Parseval: (1/N) sum x^2 = (1/N^2) sum_k |X[k]|^2. No espectro
    unilateral, os bins 0 < k < N/2 contam em dobro.
    """
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / fs)
    peso = np.full(len(f), 2.0)
    peso[0] = 1.0
    if n % 2 == 0:
        peso[-1] = 1.0
    e = peso * np.abs(X) ** 2 / n**2
    return [float(e[(f >= a) & (f < b)].sum()) for a, b in faixas]


def db10(v):
    return 10 * np.log10(v)


def main() -> int:
    print("== Etapa 3: decomposição dos sinais e projeto dos filtros analógicos ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")
    arquivos = []

    # ------------------------------------------------------------------ dados
    e2 = ler_json(config.DIR_INTERMEDIARIOS / "e2_analise_espectral.json")
    par2 = ler_json(config.DIR_PARAMETROS / "e2_parametros_analise.json")
    cor = ler_json(config.DIR_INTERMEDIARIOS / "e2_correspondencia_ruido.json")
    picos = pd.read_csv(config.DIR_TABELAS / "tab_e2_picos_sinal1.csv")
    fs = float(e2["fs_hz"])
    df_welch = float(e2["welch"]["df_hz"])
    ic95 = e2["welch"]["ic95_db"]
    faixa_dinamica = float(par2["picos_faixa_dinamica_db"]["valor"])
    tuba_lit, flautim_lit = e2["faixas_literatura_hz"]["tuba"], e2["faixas_literatura_hz"]["flautim"]
    g = float(cor["criterios"]["C3"]["evidencia"]["ganho_global"])
    nyq = fs / 2

    # ----------------------------------------- 2a. partição tuba x flautim
    # A ordem mínima depende só da razão entre as bordas (fórmulas da Seção
    # 4.3). A transição é colocada onde a razão entre picos consecutivos é
    # máxima, procurando apenas acima do limite superior da faixa fundamental
    # da tuba (nenhum corte pode dividir as fundamentais da tuba) e abaixo do
    # limite superior da faixa do flautim.
    f_pk = np.sort(picos["f_hz"].to_numpy())
    busca = f_pk[(f_pk >= tuba_lit[1] * (1 - 0.015)) & (f_pk <= flautim_lit[1] * (1 + 0.015))]
    razoes = busca[1:] / busca[:-1]
    ordem_r = np.argsort(razoes)[::-1]
    i_max = int(ordem_r[0])
    f_tuba_pico, f_flautim_pico = float(busca[i_max]), float(busca[i_max + 1])
    razoes_top = [{"f_inferior_hz": float(busca[i]), "f_superior_hz": float(busca[i + 1]),
                   "razao": float(razoes[i])} for i in ordem_r[:3]]
    picos["instrumento_atribuido"] = np.where(picos["f_hz"] <= f_tuba_pico, "tuba", "flautim")

    # ------------------------------- 2b. extensão espectral junto à lacuna
    # As notas não são linhas espectrais ideais: variações de afinação e
    # vibrato espalham a energia em torno do pico médio de Welch. A extensão
    # de cada instrumento é delimitada pelo critério de proeminência da
    # Etapa 2: a partir do pico, avança-se para dentro da lacuna enquanto o
    # espectro de Welch do Sinal 1 estiver pelo menos 10 dB acima do nível
    # de fundo da lacuna (mediana do espectro entre os dois picos).
    _, a1 = io_audio.ler_wav(config.caminho_original("sinal1"))
    _, a2 = io_audio.ler_wav(config.caminho_original("sinal2"))
    x1 = espectro.remover_dc(io_audio.para_ponto_flutuante(a1))
    x2 = espectro.remover_dc(io_audio.para_ponto_flutuante(a2))
    nseg = int(par2["welch_nperseg"]["valor"])
    proem = float(par2["picos_proeminencia_db"]["valor"])
    f_w1, amp1 = espectro.amplitude_welch(x1, fs, nseg)
    l_w1 = 20 * np.log10(amp1)
    lacuna = (f_w1 > f_tuba_pico) & (f_w1 < f_flautim_pico)
    fundo_lacuna = float(np.median(l_w1[lacuna]))
    lim_extensao = fundo_lacuna + proem
    i = int(np.argmin(np.abs(f_w1 - f_flautim_pico)))
    while l_w1[i - 1] >= lim_extensao:
        i -= 1
    f_flautim_min = float(f_w1[i])
    i = int(np.argmin(np.abs(f_w1 - f_tuba_pico)))
    while l_w1[i + 1] >= lim_extensao:
        i += 1
    f_tuba_max = float(f_w1[i])
    extensao = {"fundo_lacuna_dbfs": fundo_lacuna, "limiar_extensao_dbfs": lim_extensao,
                "pico_tuba_hz": f_tuba_pico, "pico_flautim_hz": f_flautim_pico,
                "f_tuba_max_hz": f_tuba_max, "f_flautim_min_hz": f_flautim_min}

    # -------------------------------------------- 3. especificações
    margem = df_welch / 2  # incerteza de frequência dos picos (+/- df/2)
    a_p = 1.0
    if not a_p < min(abs(ic95[0]), abs(ic95[1])):
        raise RuntimeError("Ap deve ser menor que a semilargura do IC95 da DEP.")
    l_max = float(picos["amplitude_dbfs"].max())
    limiar = l_max - faixa_dinamica
    l_max_tuba = float(picos.loc[picos["instrumento_atribuido"] == "tuba", "amplitude_dbfs"].max())
    l_max_flautim = float(picos.loc[picos["instrumento_atribuido"] == "flautim", "amplitude_dbfs"].max())
    especs = {
        "pb_tuba": {"f_p_hz": f_tuba_max + margem, "f_st_hz": f_flautim_min - margem,
                    "a_p_db": a_p, "a_s_db": round(l_max_flautim - limiar, 2)},
        "pa_flautim": {"f_p_hz": f_flautim_min - margem, "f_st_hz": f_tuba_max + margem,
                       "a_p_db": a_p, "a_s_db": round(l_max_tuba - limiar, 2)},
    }
    for chave, e in especs.items():
        e["f_p_pre_hz"] = float(an.frequencia_predistorcida(e["f_p_hz"], fs))
        e["f_st_pre_hz"] = float(an.frequencia_predistorcida(e["f_st_hz"], fs))

    parametros = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "particao_instrumentos": {
            "valor": {"pico_tuba_hz": f_tuba_pico, "pico_flautim_hz": f_flautim_pico},
            "regiao_de_busca_hz": [float(busca[0]), float(busca[-1])],
            "tres_maiores_razoes": razoes_top,
            "justificativa": "A ordem mínima de qualquer aproximação depende apenas da razão entre as "
                             "bordas. A transição foi colocada entre os picos consecutivos de maior razão, "
                             "procurando acima do limite superior da faixa fundamental da tuba (G4, "
                             "literatura) e abaixo do limite superior da faixa do flautim (C8). Picos até "
                             "pico_tuba são atribuídos à tuba (fundamentais e harmônicos); a partir de "
                             "pico_flautim, ao flautim. Atribuição coerente com o espectrograma e as "
                             "relações harmônicas da Etapa 2.",
        },
        "extensao_espectral": {
            "valor": extensao,
            "justificativa": "O pico de Welch é a frequência média de cada nota; variações de afinação "
                             "e vibrato espalham energia em torno dele (ex.: a nota D6 do flautim soa "
                             "perto de 1160 Hz em t ~ 4,1-4,6 s). A extensão de cada instrumento vai do "
                             "pico, para dentro da lacuna, enquanto o espectro de Welch do Sinal 1 fica "
                             "pelo menos 10 dB (critério de proeminência da Etapa 2) acima do nível de "
                             "fundo da lacuna (mediana do espectro entre os dois picos).",
        },
        "margem_frequencia_hz": {
            "valor": margem,
            "justificativa": "Metade da resolução da DEP de Welch (df/2): incerteza da frequência de "
                             "cada bin. As bordas recuam essa margem para dentro da faixa de transição.",
        },
        "a_p_db": {
            "valor": a_p,
            "justificativa": f"Atenuação máxima de 1 dB na banda passante: menor que a semilargura do "
                             f"intervalo de confiança de 95 % da DEP de Welch ({ic95[0]:.2f}; +{ic95[1]:.2f} dB) "
                             f"usada na caracterização, de modo que a alteração de nível na banda "
                             f"preservada fica abaixo da incerteza das próprias medidas espectrais.",
        },
        "a_s_db": {
            "valor": {k: v["a_s_db"] for k, v in especs.items()},
            "regra": "As = (maior componente do instrumento rejeitado) - (maior componente da mistura - D)",
            "nivel_maximo_mistura_dbfs": l_max, "faixa_dinamica_D_db": faixa_dinamica,
            "limiar_dbfs": limiar, "maior_componente_tuba_dbfs": l_max_tuba,
            "maior_componente_flautim_dbfs": l_max_flautim,
            "justificativa": "Depois da filtragem, todo componente do instrumento rejeitado fica abaixo "
                             "do limiar de significância da análise espectral (D = 60 dB abaixo do "
                             "maior componente da mistura, Etapa 2). Como a atenuação mínima vale em "
                             "toda a banda de rejeição, a regra também vale para aproximações com "
                             "ondulação na rejeição (Chebyshev II, elíptica).",
        },
        "criterio_selecao_aproximacao": {
            "ordem_dos_criterios": ["1. atender à máscara em toda a banda",
                                    "2. banda passante monotônica (sem ondulação)",
                                    "3. menor ordem", "4. desempate: menor variação do atraso de grupo"],
            "justificativa": "A banda passante contém os parciais do instrumento preservado, espalhados "
                             "por toda a faixa (tuba: 73-882 Hz; flautim: 1,17-8,75 kHz). Uma ondulação "
                             "de até Ap alteraria os níveis relativos desses parciais conforme a "
                             "frequência, isto é, o timbre. Entre as aproximações sem ondulação na banda "
                             "passante, a menor ordem reduz o número de coeficientes, o custo "
                             "computacional e a sensibilidade numérica (Fase 4).",
        },
        "especificacoes": especs,
    }

    # ------------------------------- 2c. decomposição por Fourier (Parseval)
    musica = g * x1
    ruido = x2 - musica  # resíduo (Etapa 2, situação A)
    fp_pb, fst_pb = especs["pb_tuba"]["f_p_hz"], especs["pb_tuba"]["f_st_hz"]
    regioes = [("Tuba (banda passante do PB)", 0.0, fp_pb), ("Transição", fp_pb, fst_pb),
               ("Flautim (banda passante do PA)", fst_pb, nyq + 1)]
    faixas = [(a, b) for _, a, b in regioes]
    p_mus, p_rui = potencia_por_faixa_fft(musica, fs, faixas), potencia_por_faixa_fft(ruido, fs, faixas)
    df_reg = pd.DataFrame({
        "regiao": [r[0] for r in regioes],
        "f_inf_hz": [round(a, 2) for a, _ in faixas],
        "f_sup_hz": [round(min(b, nyq), 2) for _, b in faixas],
        "musica_db": [round(db10(v), 2) for v in p_mus],
        "musica_fracao_pct": [round(100 * v / sum(p_mus), 4) for v in p_mus],
        "ruido_db": [round(db10(v), 2) for v in p_rui],
        "ruido_fracao_pct": [round(100 * v / sum(p_rui), 3) for v in p_rui],
        "snr_db": [round(db10(m / r), 2) for m, r in zip(p_mus, p_rui)],
    })
    arquivos.append(tabelas.salvar_tabela_csv(df_reg, "tab_e3_regioes_espectrais"))

    # ------------------------------------- 4. projeto de todas as aproximações
    linhas_comp, projetos = [], {}
    for chave, info in FILTROS.items():
        e, tipo = especs[chave], info["tipo"]
        projetos[chave] = {}
        f_pass = (np.linspace(1.0, e["f_p_hz"], 4000) if tipo == "passa-baixas"
                  else np.linspace(e["f_p_hz"], nyq, 4000))
        w_p, w_st = 2 * np.pi * e["f_p_hz"], 2 * np.pi * e["f_st_hz"]
        r = an.razao_seletividade(tipo, w_p, w_st)
        btype = "lowpass" if tipo == "passa-baixas" else "highpass"
        for ap in an.APROXIMACOES + ("eliptico",):
            if ap == "eliptico":
                n_real, n = an.ordem_eliptica(e["a_p_db"], e["a_s_db"], r)
                n_ref = signal.ellipord(w_p, w_st, e["a_p_db"], e["a_s_db"], analog=True)[0]
                zpk = signal.ellip(n, e["a_p_db"], e["a_s_db"], w_p, btype, analog=True, output="zpk")
                origem = "ordem própria; filtro de referência (scipy.signal.ellip)"
            else:
                proj = an.projetar(tipo, ap, e["f_p_hz"], e["f_st_hz"], e["a_p_db"], e["a_s_db"])
                n_real, n, zpk = proj["n_real"], proj["n"], proj["zpk"]
                ref = {"butterworth": signal.buttord, "chebyshev1": signal.cheb1ord,
                       "chebyshev2": signal.cheb2ord}[ap]
                n_ref = ref(w_p, w_st, e["a_p_db"], e["a_s_db"], analog=True)[0]
                origem = "implementação própria"
            z, p, k = zpk
            v = an.verificar_mascara(z, p, k, tipo, e["f_p_hz"], e["f_st_hz"], e["a_p_db"], e["a_s_db"], nyq)
            a_pass = an.atenuacao_db(z, p, k, 2 * np.pi * f_pass)
            d = np.diff(a_pass) if tipo == "passa-baixas" else -np.diff(a_pass)
            monotonica = bool(np.all(d >= -1e-9))
            lo, hi = sorted([w_p, w_st])
            fc = an.frequencia_atenuacao(z, p, k, 10 * np.log10(2), lo, hi) / (2 * np.pi)
            tau = an.atraso_grupo(z, p, k, 2 * np.pi * f_pass) * 1e3
            projetos[chave][ap] = {"zpk": zpk, "n": n, "n_real": n_real, "verif": v,
                                   "monotonica": monotonica, "tau_ms": tau, "f_pass": f_pass}
            linhas_comp.append({
                "filtro": info["rotulo"], "aproximacao": ROTULOS[ap], "origem": origem,
                "n_formula": round(n_real, 3), "n": n, "n_referencia_scipy": int(n_ref),
                "a_fp_db": round(v["a_fp_db"], 4), "a_fst_db": round(v["a_fst_db"], 2),
                "a_max_passante_db": round(v["a_max_passante_db"], 4),
                "a_min_rejeicao_db": round(v["a_min_rejeicao_db"], 2),
                "fc_3db_hz": round(fc, 2), "passante_monotonica": monotonica,
                "tau_max_ms": round(float(tau.max()), 3),
                "tau_variacao_ms": round(float(tau.max() - tau.min()), 3),
                "atende_mascara": v["atende"],
            })
    df_comp = pd.DataFrame(linhas_comp)
    arquivos.append(tabelas.salvar_tabela_csv(df_comp, "tab_e3_comparacao_aproximacoes"))
    if not (df_comp["n"] == df_comp["n_referencia_scipy"]).all():
        raise RuntimeError("Ordem calculada difere da referência scipy.")

    # ------------------------------------------------- 5. seleção
    selecao = {}
    for chave in FILTROS:
        cand = [(ap, d) for ap, d in projetos[chave].items()
                if ap != "eliptico" and d["verif"]["atende"] and d["monotonica"]]
        cand.sort(key=lambda t: (t[1]["n"], float(t[1]["tau_ms"].max() - t[1]["tau_ms"].min())))
        selecao[chave] = cand[0][0]
    if len(set(selecao.values())) != 1:
        print("Aviso: aproximações diferentes selecionadas para os dois filtros:", selecao)
    parametros["aproximacao_selecionada"] = selecao

    # -------------------------- 6. H_a(s) e H'_a(s) da aproximação selecionada
    saida_filtros, linhas_sec, linhas_bordas = {}, [], []
    zpk_adotado = {}
    for chave, info in FILTROS.items():
        e, tipo, ap = especs[chave], info["tipo"], selecao[chave]
        bordas_v = {"H_a": (e["f_p_hz"], e["f_st_hz"]), "H'_a": (e["f_p_pre_hz"], e["f_st_pre_hz"])}
        # Ordem mínima de cada versão (H'_a usa a razão das frequências
        # pré-distorcidas, Seção 4.3). Adota-se a MAIOR das duas nas duas
        # versões: H_a e H'_a descrevem o mesmo projeto em eixos diferentes e
        # a comparação analógico x digital (V2, Fase 4) exige a mesma ordem.
        n_min = {nome: an.projetar(tipo, ap, *b, e["a_p_db"], e["a_s_db"])["n"] for nome, b in bordas_v.items()}
        n_adotado = max(n_min.values())
        versoes = {nome: an.projetar(tipo, ap, *b, e["a_p_db"], e["a_s_db"], n=n_adotado)
                   for nome, b in bordas_v.items()}
        saida_filtros[chave] = {"tipo": tipo, "aproximacao": ap, "especificacao": e,
                                "ordem_minima": n_min, "ordem_adotada": n_adotado}
        zpk_adotado[chave] = versoes["H_a"]["zpk"]
        for nome, proj in versoes.items():
            z, p, k = proj["zpk"]
            secoes, kk = an.secoes_segunda_ordem(z, p, k)
            secoes, residual = an.normalizar_secoes(secoes, kk, tipo)
            b, a = an.zpk_para_polinomios(z, p, k)
            fp_v, fst_v = proj["f_p_hz"], proj["f_st_hz"]
            v = an.verificar_mascara(z, p, k, tipo, fp_v, fst_v, e["a_p_db"], e["a_s_db"],
                                     f_max=max(nyq, 4 * fst_v))
            lo, hi = sorted([2 * np.pi * fp_v, 2 * np.pi * fst_v])
            fc = an.frequencia_atenuacao(z, p, k, 10 * np.log10(2), lo, hi) / (2 * np.pi)
            saida_filtros[chave][nome] = {
                "f_p_hz": fp_v, "f_st_hz": fst_v, "razao": proj["razao"], "n_formula": proj["n_real"],
                "n": proj["n"], "w0_rad_s": proj["w0_rad_s"], "f0_escala_hz": proj["w0_rad_s"] / (2 * np.pi),
                "fc_3db_hz": fc, "verificacao": v,
                "zeros": {"re": np.real(z).tolist(), "im": np.imag(z).tolist()},
                "polos": {"re": np.real(p).tolist(), "im": np.imag(p).tolist()},
                "ganho_k": k, "polinomio_b": b.tolist(), "polinomio_a": a.tolist(),
                "secoes_normalizadas": secoes, "ganho_residual_secoes": residual,
            }
            for i, s in enumerate(secoes, 1):
                ordem_s = 2 if s["den"][0] else 1
                linhas_sec.append({
                    "filtro": info["rotulo"], "versao": nome, "secao": i, "ordem": ordem_s,
                    "b2": s["num"][0], "b1": s["num"][1] + 0.0, "b0": s["num"][2],  # +0.0 evita '-0.0'
                    "a1": s["den"][1] if ordem_s == 2 else np.nan,
                    "a0": s["den"][2],
                    "f0_hz": round(s["f0_hz"], 3), "q": round(s["q"], 4) if s["q"] else np.nan,
                    "fz_hz": round(s["fz_hz"], 3) if s["fz_hz"] else (0.0 if s["num"][2] == 0 else np.nan),
                })
            for borda, f_b, a_esp, rel in (("F_p", fp_v, e["a_p_db"], "<="), ("F_st", fst_v, e["a_s_db"], ">=")):
                a_obt = v["a_fp_db"] if borda == "F_p" else v["a_fst_db"]
                margem_b = a_esp - a_obt if rel == "<=" else a_obt - a_esp
                linhas_bordas.append({
                    "filtro": info["rotulo"], "versao": nome, "borda": borda, "f_hz": round(f_b, 3),
                    "especificado": f"A {rel} {a_esp:g} dB", "a_obtida_db": round(a_obt, 4),
                    "margem_db": round(margem_b, 4) + 0.0,
                    "a_max_banda_passante_db": round(v["a_max_passante_db"], 4),
                    "a_min_banda_rejeicao_db": round(v["a_min_rejeicao_db"], 3),
                    "atende": v["atende"],
                })
    df_sec = pd.DataFrame(linhas_sec)
    df_bordas = pd.DataFrame(linhas_bordas)
    arquivos.append(tabelas.salvar_tabela_csv(df_sec, "tab_e3_secoes_hs"))
    arquivos.append(tabelas.salvar_tabela_csv(df_bordas, "tab_e3_verificacao_bordas"))

    df_esp = pd.DataFrame([{
        "filtro": FILTROS[c]["rotulo"], "aproximacao": ROTULOS[selecao[c]],
        "f_p_hz": round(e["f_p_hz"], 2), "f_st_hz": round(e["f_st_hz"], 2),
        "a_p_db": e["a_p_db"], "a_s_db": e["a_s_db"],
        "razao": round(saida_filtros[c]["H_a"]["razao"], 4),
        "f_p_predistorcida_hz": round(e["f_p_pre_hz"], 2), "f_st_predistorcida_hz": round(e["f_st_pre_hz"], 2),
        "n_minimo_H_a": saida_filtros[c]["ordem_minima"]["H_a"],
        "n_minimo_H_a_predistorcido": saida_filtros[c]["ordem_minima"]["H'_a"],
        "n_adotado": saida_filtros[c]["ordem_adotada"],
        "fc_3db_hz": round(saida_filtros[c]["H_a"]["fc_3db_hz"], 2),
    } for c, e in especs.items()])
    arquivos.append(tabelas.salvar_tabela_csv(df_esp, "tab_e3_especificacoes"))

    # ---------------------------- 7. nível de cada componente após os filtros
    zpk_sel = zpk_adotado  # H_a da aproximação selecionada, na ordem adotada
    w_pk = 2 * np.pi * picos["f_hz"].to_numpy()
    df_cmp = picos[["f_hz", "amplitude_dbfs", "nota_proxima", "instrumento_atribuido"]].copy()
    for c, rot in (("pb_tuba", "pb"), ("pa_flautim", "pa")):
        att = an.atenuacao_db(*zpk_sel[c], w_pk)
        df_cmp[f"atenuacao_{rot}_db"] = np.round(att, 2)
        df_cmp[f"nivel_apos_{rot}_dbfs"] = np.round(picos["amplitude_dbfs"].to_numpy() - att, 2)
    eh_tuba = df_cmp["instrumento_atribuido"] == "tuba"
    df_cmp["criterio_atendido"] = np.where(
        eh_tuba,
        (df_cmp["atenuacao_pb_db"] <= a_p + 1e-9) & (df_cmp["nivel_apos_pa_dbfs"] <= limiar + 1e-9),
        (df_cmp["atenuacao_pa_db"] <= a_p + 1e-9) & (df_cmp["nivel_apos_pb_dbfs"] <= limiar + 1e-9))
    arquivos.append(tabelas.salvar_tabela_csv(df_cmp, "tab_e3_verificacao_componentes"))

    # Redução teórica da potência de ruído branco (classe: calculado):
    # fração = (1/(fs/2)) * integral_0^{fs/2} |H(j 2 pi f)|^2 df
    f_grade = np.linspace(0, nyq, 200001)
    reducao_ruido = {}
    for c in FILTROS:
        h2 = np.abs(an.resposta_frequencia(*zpk_sel[c], 2 * np.pi * f_grade)) ** 2
        fr = float(np.trapezoid(h2, f_grade) / nyq)
        reducao_ruido[c] = {"fracao_potencia": fr, "reducao_db": float(-db10(fr))}

    # -------------------------------------------------------------- figuras
    graficos.configurar_estilo_ieee()
    f_w, dep_m = espectro.dep_welch(musica, fs, nseg)
    _, dep_r = espectro.dep_welch(ruido, fs, nseg)
    fst_pa = especs["pa_flautim"]["f_st_hz"]

    fig, eixo = plt.subplots(figsize=(graficos.LARGURA_COLUNA_IN, 2.2))
    eixo.semilogx(f_w[1:], db10(dep_m[1:]), color="black", label="Música (g·Sinal 1)")
    eixo.semilogx(f_w[1:], db10(dep_r[1:]), color="0.55", label="Ruído (resíduo)")
    eixo.axvspan(fp_pb, fst_pb, color="0.85", lw=0, label="Faixa de transição")
    y_top = float(np.ceil(db10(dep_m[1:]).max() / 10) * 10 + 10)
    eixo.set_ylim(-150, y_top)
    for x_, txt in ((np.sqrt(20 * fp_pb), "tuba"), (np.sqrt(fst_pb * 20000), "flautim")):
        eixo.text(x_, y_top - 3, txt, ha="center", va="top", fontsize=7,
                  bbox={"fc": "white", "ec": "none", "pad": 0.5})
    graficos.eixo_frequencia_log(eixo, 20, 24000)
    eixo.set_xlabel("Frequência f (Hz)")
    eixo.set_ylabel("DEP (dB re FS²/Hz)")
    eixo.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e3_regioes_espectrais")

    fig, eixos = plt.subplots(2, 1, figsize=(graficos.LARGURA_COLUNA_IN, 3.6), sharex=True)
    f_plot = np.linspace(1, 3000, 6000)
    for eixo, c, letra in zip(eixos, FILTROS, "ab"):
        e = especs[c]
        ga = -an.atenuacao_db(*zpk_sel[c], 2 * np.pi * f_plot)
        y0, y1 = -100, 5
        if FILTROS[c]["tipo"] == "passa-baixas":
            eixo.fill_between([0, e["f_p_hz"]], y0, -e["a_p_db"], color="0.85", lw=0)
            eixo.fill_between([e["f_st_hz"], 3000], -e["a_s_db"], y1, color="0.85", lw=0)
        else:
            eixo.fill_between([e["f_p_hz"], 3000], y0, -e["a_p_db"], color="0.85", lw=0)
            eixo.fill_between([0, e["f_st_hz"]], -e["a_s_db"], y1, color="0.85", lw=0)
        eixo.plot(f_plot, ga, color="black")
        eixo.set_ylim(y0, y1)
        eixo.set_xlim(0, 3000)
        eixo.set_ylabel(r"$|H_a(j2\pi F)|$ (dB)")
        n_sel = saida_filtros[c]["H_a"]["n"]
        eixo.set_title(f"({letra}) {FILTROS[c]['rotulo']}: {ROTULOS[selecao[c]]}, N = {n_sel}",
                       loc="left")
    eixos[-1].set_xlabel("Frequência analógica F (Hz)")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e3_resposta_analogica")

    estilos = {"butterworth": ("black", ":"), "chebyshev1": ("0.45", "--"),
               "chebyshev2": ("black", "-"), "eliptico": ("0.45", "-.")}
    fig, eixos = plt.subplots(3, 1, figsize=(graficos.LARGURA_COLUNA_IN, 4.6))
    e = especs["pb_tuba"]
    f_a = np.linspace(1, 2000, 8000)
    for ap, d in projetos["pb_tuba"].items():
        cor_, ls = estilos[ap]
        rot = f"{ROTULOS[ap]} (N = {d['n']})"
        eixos[0].plot(f_a, -an.atenuacao_db(*d["zpk"], 2 * np.pi * f_a), color=cor_, ls=ls, label=rot)
        eixos[1].plot(d["f_pass"], -an.atenuacao_db(*d["zpk"], 2 * np.pi * d["f_pass"]), color=cor_, ls=ls)
        eixos[2].plot(d["f_pass"], d["tau_ms"], color=cor_, ls=ls)
    eixos[0].set_ylim(-100, 5)
    eixos[0].set_xlim(0, 2000)
    eixos[0].axvspan(e["f_p_hz"], e["f_st_hz"], color="0.9", lw=0)
    eixos[0].set_ylabel(r"$|H_a(j2\pi F)|$ (dB)")
    eixos[0].legend(loc="lower left", frameon=False, fontsize=6)
    eixos[0].set_title("(a) Resposta de módulo", loc="left")
    eixos[1].axhline(-e["a_p_db"], color="0.6", lw=0.5)
    eixos[1].set_ylim(-1.3, 0.15)
    eixos[1].set_xlim(0, e["f_p_hz"])
    eixos[1].set_ylabel(r"$|H_a(j2\pi F)|$ (dB)")
    eixos[1].set_title("(b) Detalhe da banda passante", loc="left")
    eixos[2].set_xlim(0, e["f_p_hz"])
    eixos[2].set_ylabel("Atraso de grupo (ms)")
    eixos[2].set_title("(c) Atraso de grupo na banda passante", loc="left")
    for eixo in eixos:
        eixo.set_xlabel("Frequência analógica F (Hz)")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e3_comparacao_aproximacoes")

    fig, eixos = plt.subplots(1, 2, figsize=(graficos.LARGURA_COLUNA_IN, 2.3))
    for eixo, c, letra in zip(eixos, FILTROS, "ab"):
        z, p, _ = zpk_sel[c]
        eixo.plot(np.real(p) / 2e3 / np.pi, np.imag(p) / 2e3 / np.pi, "x", color="black", ms=4, mew=0.7)
        eixo.plot(np.real(z) / 2e3 / np.pi, np.imag(z) / 2e3 / np.pi, "o", mfc="none", color="black",
                  ms=4, mew=0.7)
        eixo.axvline(0, color="0.5", lw=0.5)
        eixo.set_xlabel("σ/2π (kHz)")
        eixo.set_title(f"({letra}) {FILTROS[c]['rotulo'].split(' (')[0]}", loc="left")
    eixos[0].set_ylabel("Ω/2π (kHz)")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e3_polos_zeros")

    # ------------------------------------------------------------ gravação
    io_audio.garantir_caminho_gravacao(config.DIR_PARAMETROS / "e3_especificacoes_filtros.json").write_text(
        json.dumps(parametros, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    saida = {"gerado_em": datetime.now().isoformat(timespec="seconds"), "fs_hz": fs,
             "observacao": "H_a: filtro de especificação (bordas reais). H'_a: filtro pré-distorcido, "
                           "a ser discretizado pela bilinear na Fase 4. Seções normalizadas com ganho "
                           "unitário na banda passante; produto das seções = H(s).",
             "filtros": saida_filtros, "reducao_ruido_branco": reducao_ruido,
             "potencia_regioes": df_reg.to_dict(orient="records")}
    destino = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e3_filtros_analogicos.json")
    destino.write_text(json.dumps(saida, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos += [config.DIR_PARAMETROS / "e3_especificacoes_filtros.json", destino]

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK\n")
    print(f"Partição por picos: tuba <= {f_tuba_pico} Hz | flautim >= {f_flautim_pico} Hz; "
          f"maiores razões: {razoes_top}")
    print(f"Extensão espectral: {json.dumps(extensao)}")
    print(f"Limiar = {l_max:.2f} - {faixa_dinamica:g} = {limiar:.2f} dBFS")
    print("\nRegiões:\n" + tabelas.para_markdown(df_reg))
    print("\nEspecificações:\n" + tabelas.para_markdown(df_esp))
    print("\nComparação:\n" + tabelas.para_markdown(df_comp.drop(columns=["origem"])))
    print("\nSeleção:", selecao)
    print("\nBordas:\n" + tabelas.para_markdown(df_bordas))
    print("\nSeções:\n" + tabelas.para_markdown(df_sec))
    falhas = df_cmp[~df_cmp["criterio_atendido"]]
    print(f"\nComponentes: {len(df_cmp)} verificados; {len(falhas)} fora do critério")
    if len(falhas):
        print(tabelas.para_markdown(falhas))
    print("\nRedução teórica de ruído branco:", json.dumps(reducao_ruido, ensure_ascii=False))
    print("\nArquivos gerados:")
    for q in arquivos:
        print("  ", Path(q).relative_to(config.RAIZ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
