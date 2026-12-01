"""Etapa 4b — Equações de diferenças e suas três verificações (PROMPT 2.4; O4).

Verificações (PLANEJAMENTO_FASE0.md, Seção 4.6), para as duas formas da
equação (global de ordem N e por seção de 2ª ordem):
  1. resposta ao impulso calculada em laço = referência scipy (lfilter/sosfilt);
  2. DFT de uma resposta ao impulso suficientemente longa = H(z) em z = e^{jw};
  3. senoides de teste: amplitude e fase em regime = |H| e arg H na frequência.

Frequências das senoides, tiradas dos dados: o componente mais grave e o mais
agudo do Sinal 1, o componente mais forte de cada instrumento (Etapa 3) e as
bordas dos filtros (884,03 e 1146,24 Hz).

Uso:  .venv/Scripts/python.exe codigo/etapas/e4b_equacoes_diferencas.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import mpmath as mp  # noqa: E402  (dependência do sympy; aritmética de alta precisão)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import signal  # noqa: E402

from pds import config, discretizacao as dz, equacao_diferencas as ed, graficos, io_audio, tabelas  # noqa: E402

ROTULOS = {"pb_tuba": "Passa-baixas (tuba)", "pa_flautim": "Passa-altas (flautim)"}


def regiao(tipo: str, f: float, fp: float, fst: float) -> str:
    if tipo == "passa-baixas":
        return "passante" if f <= fp + 1e-6 else ("rejeição" if f >= fst - 1e-6 else "transição")
    return "passante" if f >= fp - 1e-6 else ("rejeição" if f <= fst + 1e-6 else "transição")


def db(v):
    return 20 * np.log10(np.abs(v))


def convolucao_mp(p, q):
    """Produto de polinômios em aritmética mpmath (sem arredondamento de precisão dupla)."""
    r = [mp.mpf(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            r[i + j] += x * y
    return r


def modulo_db_mp(b, a, f, fs):
    """20 log10 |B(e^jw)/A(e^jw)| avaliado em mpmath (coeficientes em potências de z^-1).

    Coeficientes mpmath são usados como estão (sem passar por float, o que os
    arredondaria de volta para precisão dupla); floats são convertidos exatamente.
    """
    def conv(c):
        return c if isinstance(c, mp.mpf) else mp.mpf(float(c))
    zi = mp.exp(-1j * 2 * mp.pi * mp.mpf(f) / fs)
    num = sum(conv(c) * zi**k for k, c in enumerate(b))
    den = sum(conv(c) * zi**k for k, c in enumerate(a))
    return float(20 * mp.log10(abs(num / den)))


def main() -> int:
    print("== Etapa 4b: equações de diferenças e verificações ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")
    arquivos = []

    e4a = json.loads((config.DIR_INTERMEDIARIOS / "e4a_filtros_digitais.json").read_text(encoding="utf-8"))
    e3 = json.loads((config.DIR_INTERMEDIARIOS / "e3_filtros_analogicos.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(config.DIR_TABELAS / "tab_e3_verificacao_componentes.csv")
    fs = float(e4a["fs_hz"])

    # Frequências de teste (dados): extremos, componentes mais fortes, bordas
    tuba = comp[comp["instrumento_atribuido"] == "tuba"]
    flautim = comp[comp["instrumento_atribuido"] == "flautim"]
    esp_pb = e3["filtros"]["pb_tuba"]["especificacao"]
    f_teste = {
        "componente mais grave do Sinal 1": float(comp["f_hz"].min()),
        "componente mais forte da tuba": float(tuba.loc[tuba["amplitude_dbfs"].idxmax(), "f_hz"]),
        "borda da tuba (F_p do PB, F_st do PA)": float(esp_pb["f_p_hz"]),
        "borda do flautim (F_st do PB, F_p do PA)": float(esp_pb["f_st_hz"]),
        "componente mais forte do flautim": float(flautim.loc[flautim["amplitude_dbfs"].idxmax(), "f_hz"]),
        "componente mais agudo do Sinal 1": float(comp["f_hz"].max()),
    }

    linhas_imp, linhas_sen, linhas_diag, saida, curvas = [], [], [], {}, {}
    for chave, f4 in e4a["filtros"].items():
        sos, g = np.array(f4["sos"]), float(f4["ganho"])
        b, a = np.array(f4["polinomio_b"]), np.array(f4["polinomio_a"])
        polos = np.array(f4["polos"]["re"]) + 1j * np.array(f4["polos"]["im"])
        esp = e3["filtros"][chave]["especificacao"]

        # Comprimento: potência de 2 >= 4x o tempo para o modo mais lento cair a 1e-12
        n_dec = ed.amostras_ate_decair(polos, 1e-12)
        n_imp = int(2 ** np.ceil(np.log2(4 * n_dec)))
        d = ed.impulso(n_imp)

        # ---------------------------------------------- verificação 1: impulso
        h_sec = ed.equacao_diferencas_secoes(sos, g, d)
        h_glb = ed.equacao_diferencas(b, a, d)
        h_ref_sec = g * signal.sosfilt(sos, d)
        h_ref_glb = signal.lfilter(b, a, d)
        # ---------------------------------------------- verificação 2: DFT
        omega = 2 * np.pi * np.arange(n_imp // 2 + 1) / n_imp
        h_exata = dz.resposta_sos(sos, g, omega)  # H(z) da cascata (forma de referência)
        H_sec, H_glb = np.fft.rfft(h_sec), np.fft.rfft(h_glb)
        H_glb_proprio = dz.resposta_z(b, a, omega)
        passante = np.abs(h_exata) >= 10 ** (-1 / 20)
        itens = [
            ("1. Impulso: equação por seção × scipy.sosfilt (erro absoluto máx.)", "seções",
             float(np.max(np.abs(h_sec - h_ref_sec)))),
            ("1. Impulso: equação global × scipy.lfilter (erro absoluto máx.)", "global",
             float(np.max(np.abs(h_glb - h_ref_glb)))),
            ("1. Impulso: global × por seção (mesmo H(z), erro absoluto máx.)", "global",
             float(np.max(np.abs(h_glb - h_sec)))),
            ("2. DFT de h[n] × H(e^jw) da própria forma (erro absoluto máx.)", "seções",
             float(np.max(np.abs(H_sec - h_exata)))),
            ("2. DFT de h[n] × H(e^jw) da própria forma (erro absoluto máx.)", "global",
             float(np.max(np.abs(H_glb - H_glb_proprio)))),
            ("2. DFT de h[n] global × H(e^jw) da cascata, banda passante (erro máx. em dB)", "global",
             float(np.max(np.abs(db(H_glb[passante]) - db(h_exata[passante]))))),
            ("Cauda: max |h[n]| nas últimas 10 % das amostras (truncamento)", "seções",
             float(np.max(np.abs(h_sec[-n_imp // 10:])))),
            ("Estabilidade BIBO: soma de |h[n]|", "seções", float(np.sum(np.abs(h_sec)))),
        ]
        for nome, forma, valor in itens:
            linhas_imp.append({"filtro": ROTULOS[chave], "verificacao": nome, "forma": forma, "valor": valor})

        # ---------------------------------------------- verificação 3: senoides
        inicio = n_imp  # transitório desprezível (|p|^n << 1e-12)
        n_tot = inicio + 4800  # + 0,1 s de regime para o ajuste
        n = np.arange(n_tot)
        for desc, f in f_teste.items():
            x = np.cos(2 * np.pi * f * n / fs)
            h_teo = dz.resposta_sos(sos, g, [2 * np.pi * f / fs])[0]
            linha = {"filtro": ROTULOS[chave], "frequencia_hz": f, "descricao": desc,
                     "regiao": regiao(f4["tipo"], f, esp["f_p_hz"], esp["f_st_hz"]),
                     "h_teorico_db": round(float(db(h_teo)), 4)}
            for forma, func in (("secoes", lambda xx: ed.equacao_diferencas_secoes(sos, g, xx)),
                                ("global", lambda xx: ed.equacao_diferencas(b, a, xx))):
                amp, fase = ed.amplitude_fase_senoide(func(x), f, fs, inicio)
                linha[f"medido_{forma}_db"] = round(float(db(amp)), 4)
                linha[f"erro_{forma}_db"] = float(db(amp) - db(h_teo))
                linha[f"erro_fase_{forma}_graus"] = float(np.degrees(np.angle(np.exp(1j * (fase - np.angle(h_teo))))))
            linhas_sen.append(linha)

        # ------------- diagnóstico da forma global (alta precisão, mpmath)
        # Separa as duas causas possíveis do desvio da forma global:
        # (a) arredondamento dos COEFICIENTES para precisão dupla;
        # (b) arredondamento das OPERAÇÕES na recursão.
        # Os coeficientes exatos são a expansão do produto das seções em 60
        # dígitos; |H| é avaliado em 60 dígitos para os dois conjuntos.
        mp.mp.dps = 60
        B_ex, A_ex = [mp.mpf(1)], [mp.mpf(1)]
        for l in sos:
            bl, al = (l[:2], l[3:5]) if (l[2] == 0.0 and l[5] == 0.0) else (l[:3], l[3:])
            B_ex = convolucao_mp(B_ex, [mp.mpf(float(v)) for v in bl])
            A_ex = convolucao_mp(A_ex, [mp.mpf(float(v)) for v in al])
        B_ex = [c * mp.mpf(g) for c in B_ex]
        dif_b = max(abs(float(B_ex[i]) - b[i]) for i in range(len(b)))
        dif_a = max(abs(float(A_ex[i]) - a[i]) for i in range(len(a)))
        for desc, f in f_teste.items():
            linhas_diag.append({
                "filtro": ROTULOS[chave], "frequencia_hz": f, "descricao": desc,
                "h_cascata_db": round(float(db(dz.resposta_sos(sos, g, [2 * np.pi * f / fs])[0])), 3),
                "h_coef_exatos_60dig_db": round(modulo_db_mp(B_ex, A_ex, f, fs), 3),
                "h_coef_double_60dig_db": round(modulo_db_mp(b, a, f, fs), 3),
                "max_dif_coef_b": dif_b, "max_dif_coef_a": dif_a,
            })

        curvas[chave] = {"h": h_sec, "f": omega * fs / (2 * np.pi), "H": h_exata, "H_sec": H_sec, "H_glb": H_glb}
        saida[chave] = {
            "n_amostras_decaimento_1e-12": n_dec, "n_impulso": n_imp,
            "equacoes_secoes_latex": [ed.latex_equacao_secao(l, i) for i, l in enumerate(sos, 1)],
            "equacao_global": f"y[n] = sum_{{k=0}}^{{{len(b) - 1}}} b_k x[n-k] - sum_{{k=1}}^{{{len(a) - 1}}} a_k y[n-k] "
                              f"(coeficientes em tab_e4_coeficientes_forma_direta.csv)",
            "encadeamento": "x_1[n] = x[n]; x_{i+1}[n] = y_i[n]; y[n] = g y_L[n], g = %.15g" % g,
        }

    df_imp, df_sen = pd.DataFrame(linhas_imp), pd.DataFrame(linhas_sen)
    arquivos.append(tabelas.salvar_tabela_csv(df_imp, "tab_e4b_verificacao_impulso_dft"))
    arquivos.append(tabelas.salvar_tabela_csv(df_sen, "tab_e4b_senoides"))
    df_diag = pd.DataFrame(linhas_diag)
    arquivos.append(tabelas.salvar_tabela_csv(df_diag, "tab_e4b_diagnostico_forma_global"))

    # Critérios das verificações (forma por seção, que é a referência de H(z))
    sec = df_imp[df_imp["forma"] == "seções"]
    ok_imp = bool(sec[sec["verificacao"].str.startswith("1.")]["valor"].max() < 1e-12)
    ok_dft = bool(sec[sec["verificacao"].str.startswith("2.")]["valor"].max() < 1e-10)
    ok_sen = bool(df_sen["erro_secoes_db"].abs().max() < 1e-6 and df_sen["erro_fase_secoes_graus"].abs().max() < 1e-5)
    criterios = {"1_impulso_secoes_vs_referencia": ok_imp, "2_dft_secoes_vs_Hz": ok_dft, "3_senoides_secoes": ok_sen}

    # ------------------------------------------------------------- figuras
    graficos.configurar_estilo_ieee()
    fig, eixos = plt.subplots(2, 1, figsize=(graficos.LARGURA_COLUNA_IN, 3.2), sharex=True)
    n_mostra = int(0.03 * fs)  # 30 ms
    for eixo, chave, letra in zip(eixos, curvas, "ab"):
        h = curvas[chave]["h"][:n_mostra]
        eixo.plot(np.arange(n_mostra) / fs * 1e3, h, color="black")
        eixo.set_ylabel("h[n]")
        eixo.set_title(f"({letra}) {ROTULOS[chave]}", loc="left")
    eixos[-1].set_xlabel(r"Tempo $n/f_s$ (ms)")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_resposta_impulso")

    fig, eixos = plt.subplots(3, 1, figsize=(graficos.LARGURA_COLUNA_IN, 4.6))
    for eixo, chave, letra in zip(eixos[:2], curvas, "ab"):
        c = curvas[chave]
        m = c["f"] <= 3000
        eixo.plot(c["f"][m], db(c["H"][m]), color="black", label=r"$H(e^{j\omega})$ (cascata)")
        passo = 6
        eixo.plot(c["f"][m][::passo], db(c["H_sec"][m][::passo]), "o", ms=1.6, mfc="none", mew=0.4,
                  color="0.35", label="DFT de h[n] (seções)")
        eixo.plot(c["f"][m], db(c["H_glb"][m]), "--", color="0.55", label="DFT de h[n] (global)")
        eixo.set_ylim(-110, 5)
        eixo.set_xlim(0, 3000)
        eixo.set_ylabel("Módulo (dB)")
        eixo.set_xlabel("Frequência f (Hz)")
        eixo.set_title(f"({letra}) {ROTULOS[chave]}", loc="left")
    eixos[0].legend(loc="lower left", frameon=False, fontsize=6)
    for chave, cor_ in (("pb_tuba", "black"), ("pa_flautim", "0.55")):
        c = curvas[chave]
        rot = ROTULOS[chave].split(" (")[0]
        eixos[2].semilogy(c["f"], np.abs(c["H_sec"] - c["H"]) + 1e-18, color=cor_, ls="-", label=f"{rot}, seções")
        eixos[2].semilogy(c["f"], np.abs(c["H_glb"] - c["H"]) + 1e-18, color=cor_, ls=":", label=f"{rot}, global")
    eixos[2].set_xlim(0, 3000)
    eixos[2].set_ylim(1e-17, 1e10)
    eixos[2].set_xlabel("Frequência f (Hz)")
    eixos[2].set_ylabel(r"$|\Delta H|$")
    eixos[2].set_title(r"(c) Desvio em relação a $H(e^{j\omega})$ da cascata", loc="left")
    eixos[2].legend(loc="upper right", frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_verificacao_dft")

    destino = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e4b_equacoes_diferencas.json")
    destino.write_text(json.dumps({"gerado_em": datetime.now().isoformat(timespec="seconds"), "fs_hz": fs,
                                   "frequencias_teste_hz": f_teste, "criterios_secao_4_6": criterios,
                                   "filtros": saida}, indent=2, ensure_ascii=False, default=float),
                       encoding="utf-8")
    arquivos.append(destino)

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK\n")
    for chave, s in saida.items():
        print(f"{ROTULOS[chave]}: decaimento a 1e-12 em {s['n_amostras_decaimento_1e-12']} amostras; "
              f"impulso com {s['n_impulso']} amostras")
        for eq in s["equacoes_secoes_latex"]:
            print("   ", eq)
    pd.set_option("display.width", 250)
    print("\nImpulso e DFT:\n" + df_imp.to_string(index=False))
    print("\nSenoides:\n" + df_sen.to_string(index=False))
    print("\nDiagnóstico da forma global:\n" + df_diag.to_string(index=False))
    print("\nCritérios (forma por seção):", criterios)
    print("\nArquivos gerados:")
    for q in arquivos:
        print("  ", Path(q).relative_to(config.RAIZ))
    return 0 if all(criterios.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
