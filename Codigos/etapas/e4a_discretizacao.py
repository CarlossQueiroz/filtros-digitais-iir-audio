"""Etapa 4a — Método de discretização, dedução simbólica, H(z) e coeficientes (PROMPT 2.4; O1-O3).

Fluxo:
  1. Integridade dos originais.
  2. O1 — dados que sustentam a escolha do método:
       * invariância ao impulso: |H_a| em fs/2 (aliasing) para os dois filtros;
       * bilinear SEM pré-distorção: atenuação que o filtro digital teria nas
         bordas especificadas, comparada à especificação.
  3. O2 — dedução simbólica (sympy) da bilinear numa seção genérica de 2ª e
     de 1ª ordem, do mapeamento de frequências e da estabilidade.
  4. O3 — H(z) de cada filtro, a partir de H'_a(s) (Fase 3): seções de 2ª
     ordem, polos e zeros, polinômios expandidos; conferência com scipy.
  5. Dados para o critério C1 (decisão na Fase 4c): sensibilidade da forma
     expandida (polinômios de ordem 11 e 12).
  6. Tabelas, figura, JSON.

Uso:  .venv/Scripts/python.exe codigo/etapas/e4a_discretizacao.py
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

from pds import analogico as an, config, discretizacao as dz, graficos, io_audio, tabelas  # noqa: E402

ROTULOS = {"pb_tuba": "Passa-baixas (tuba)", "pa_flautim": "Passa-altas (flautim)"}


def zpk_de(d: dict):
    """Reconstrói (z, p, k) a partir do dicionário gravado na Fase 3."""
    z = np.array(d["zeros"]["re"]) + 1j * np.array(d["zeros"]["im"])
    p = np.array(d["polos"]["re"]) + 1j * np.array(d["polos"]["im"])
    return z, p, float(d["ganho_k"])


def emparelhar(a, b):
    """Maior distância entre raízes de a e b, emparelhadas pela mais próxima."""
    b = list(np.asarray(b, complex))
    pior = 0.0
    for r in np.asarray(a, complex):
        i = int(np.argmin([abs(r - q) for q in b]))
        pior = max(pior, abs(r - b[i]))
        b.pop(i)
    return pior


def main() -> int:
    print("== Etapa 4a: discretização (método, dedução simbólica, H(z), coeficientes) ==")
    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade inicial: OK")
    arquivos = []

    e3 = json.loads((config.DIR_INTERMEDIARIOS / "e3_filtros_analogicos.json").read_text(encoding="utf-8"))
    par3 = json.loads((config.DIR_PARAMETROS / "e3_especificacoes_filtros.json").read_text(encoding="utf-8"))
    fs = float(e3["fs_hz"])
    nyq = fs / 2
    margem = float(par3["margem_frequencia_hz"]["valor"])

    # ------------------------------------------------------------ 2. O1
    linhas_metodo, invariancia = [], {}
    for chave, f3 in e3["filtros"].items():
        e = f3["especificacao"]
        zha, pha, kha = zpk_de(f3["H_a"])
        # Invariância ao impulso: H(e^jw) = (1/T) sum_k H_a(j(W + 2 pi k/T)); se
        # |H_a| não for desprezível acima de fs/2, as réplicas se sobrepõem.
        a_nyq = float(an.atenuacao_db(zha, pha, kha, [2 * np.pi * nyq])[0])
        invariancia[chave] = {
            "atenuacao_em_fs2_db": a_nyq,
            "observacao": ("|H_a| não decai acima de fs/2 (ganho unitário em F -> inf): as réplicas "
                           "espectrais se sobrepõem integralmente; método inaplicável."
                           if f3["tipo"] == "passa-altas" else
                           "|H_a| em fs/2 está só %.1f dB abaixo da banda passante, perto de As = %.2f dB: "
                           "o aliasing comprometeria a margem da rejeição, e os zeros de transmissão "
                           "da Chebyshev II não são preservados pelo método." % (a_nyq, e["a_s_db"]))}
        # Bilinear SEM pré-distorção, aplicada a H_a: o digital em f vale H_a em
        # F = (fs/pi) tan(pi f/fs); a borda analógica F aparece em f < F.
        for borda, f_esp, a_esp, rel in (("F_p", e["f_p_hz"], e["a_p_db"], "<="),
                                          ("F_st", e["f_st_hz"], e["a_s_db"], ">=")):
            f_desl = float(dz.frequencia_sem_predistorcao(f_esp, fs))
            a_sem = float(an.atenuacao_db(zha, pha, kha, [2 * np.pi * an.frequencia_predistorcida(f_esp, fs)])[0])
            zpre, ppre, kpre = zpk_de(f3["H'_a"])
            a_com = float(an.atenuacao_db(zpre, ppre, kpre, [2 * np.pi * an.frequencia_predistorcida(f_esp, fs)])[0])
            ok = (lambda v: v <= a_esp + 1e-9) if rel == "<=" else (lambda v: v >= a_esp - 1e-9)
            linhas_metodo.append({
                "filtro": ROTULOS[chave], "borda": borda, "f_especificada_hz": round(f_esp, 3),
                "f_onde_cai_sem_predistorcao_hz": round(f_desl, 3),
                "deslocamento_hz": round(f_desl - f_esp, 3), "margem_de_projeto_hz": round(margem, 3),
                "especificado": f"A {rel} {a_esp:g} dB",
                "a_digital_sem_predistorcao_db": round(a_sem, 4), "atende_sem": ok(a_sem),
                "a_digital_com_predistorcao_db": round(a_com, 4), "atende_com": ok(a_com),
            })
    df_metodo = pd.DataFrame(linhas_metodo)
    arquivos.append(tabelas.salvar_tabela_csv(df_metodo, "tab_e4_justificativa_predistorcao"))

    # ------------------------------------------------------------ 3. O2
    ded = dz.deducao_simbolica()
    sim = ded["simbolos"]

    # ------------------------------------------------------------ 4. O3
    saida, linhas_sos, linhas_pz, linhas_dir, linhas_conf = {}, [], [], [], []
    for chave, f3 in e3["filtros"].items():
        hpre = f3["H'_a"]
        z, p, k = zpk_de(hpre)
        secoes, g = hpre["secoes_normalizadas"], float(hpre["ganho_residual_secoes"])
        sos, g = dz.cascata_bilinear(secoes, g, fs)
        zd, pd_, kd = dz.bilinear_zpk(z, p, k, fs)
        zs, ps = dz.raizes_sos(sos)
        b, a = dz.sos_para_polinomios(sos, g)

        # Conferências
        err_sec, err_sim = 0.0, 0.0
        for sec, linha in zip(secoes, sos):
            num = np.trim_zeros(np.array(sec["num"]), "f")
            den = np.trim_zeros(np.array(sec["den"]), "f")
            br, ar = signal.bilinear(num, den, fs)
            n = len(ar)
            err_sec = max(err_sec, float(np.max(np.abs(linha[:n] - br) / np.maximum(np.abs(br), 1e-300)
                                                 * (np.abs(br) > 0))),
                          float(np.max(np.abs(linha[3:3 + n] - ar))))
            if n == 3:  # fórmulas simbólicas avaliadas nos coeficientes reais
                B0, B1, B2 = sim["B"]
                A0, A1, A2 = sim["A"]
                val = {sim["K"]: 2 * fs, B2: sec["num"][0], B1: sec["num"][1], B0: sec["num"][2],
                       A2: sec["den"][0], A1: sec["den"][1], A0: sec["den"][2]}
                for i, nome in enumerate(("b0", "b1", "b2")):
                    v = float(ded["segunda_ordem"][nome].subs(val))
                    err_sim = max(err_sim, abs(v - linha[i]) / max(abs(linha[i]), 1e-300))
                for i, nome in ((4, "a1"), (5, "a2")):
                    v = float(ded["segunda_ordem"][nome].subs(val))
                    err_sim = max(err_sim, abs(v - linha[i]) / abs(linha[i]))
        zr, pr, kr = signal.bilinear_zpk(z, p, k, fs)
        omega = np.linspace(1e-4, np.pi - 1e-4, 20000)
        h_sos = dz.resposta_sos(sos, g, omega)
        h_ref = signal.freqz_zpk(zr, pr, kr, worN=omega)[1]
        h_ana = an.resposta_frequencia(z, p, k, 2 * fs * np.tan(omega / 2))
        conf = [
            ("Seções: fórmulas fechadas × scipy.signal.bilinear (erro relativo máx.)", err_sec, 1e-10),
            ("Seções: expressões simbólicas (sympy) × fórmulas fechadas (erro relativo máx.)", err_sim, 1e-12),
            ("Polos: mapeamento zpk próprio × scipy.signal.bilinear_zpk (dist. máx.)", emparelhar(pd_, pr), 1e-10),
            ("Zeros: mapeamento zpk próprio × scipy.signal.bilinear_zpk (dist. máx.)", emparelhar(zd, zr), 1e-10),
            ("Ganho zpk: próprio × scipy (erro relativo)", abs(kd - kr) / abs(kr), 1e-10),
            ("Polos: raízes das seções × mapeamento zpk (dist. máx.)", emparelhar(ps, pd_), 1e-10),
            ("Resposta: cascata × scipy (erro relativo máx. de |H|, 0 < w < pi)",
             float(np.max(np.abs(h_sos - h_ref) / np.maximum(np.abs(h_ref), 1e-12))), 1e-8),
            ("Resposta: cascata × H'_a(jK tan(w/2)) (erro relativo máx.)",
             float(np.max(np.abs(h_sos - h_ana) / np.maximum(np.abs(h_ana), 1e-12))), 1e-8),
            ("Estabilidade: maior |polo|", float(np.max(np.abs(pd_))), 1.0),
            ("Zeros sobre o círculo unitário: max | |z| - 1 |", float(np.max(np.abs(np.abs(zd) - 1))), 1e-10),
        ]
        for nome, valor, lim in conf:
            linhas_conf.append({"filtro": ROTULOS[chave], "verificacao": nome, "valor": valor,
                                "limite": lim, "atende": bool(valor < lim)})

        # Dados para C1: sensibilidade da forma expandida
        polos_dir = np.roots(a)
        dp_dir = emparelhar(polos_dir, pd_)
        banda = omega[np.abs(h_sos) > 10 ** (-1 / 20)]  # banda passante (|H| > -1 dB)
        h_dir = dz.resposta_z(b, a, banda)
        h_cas = dz.resposta_sos(sos, g, banda)
        err_dir = float(np.max(np.abs(h_dir - h_cas) / np.abs(h_cas)))
        # Arredondamento dos coeficientes a 7 algarismos significativos (ordem de
        # grandeza da precisão simples): efeito nos polos de cada forma.
        arred = lambda v: np.array([float(f"{x:.7g}") for x in v])  # noqa: E731
        dp_dir_q = emparelhar(np.roots(arred(a)), pd_)
        _, ps_q = dz.raizes_sos(np.array([np.concatenate([arred(l[:3]), arred(l[3:])]) for l in sos]))
        dp_sos_q = emparelhar(ps_q, pd_)
        c1 = {"ordem": len(a) - 1, "maior_raio_polo": float(np.max(np.abs(pd_))),
              "menor_distancia_polo_a_z1": float(np.min(np.abs(1 - pd_))),
              "maior_coef_A": float(np.max(np.abs(a))), "maior_coef_B": float(np.max(np.abs(b))),
              "desvio_polos_raizes_A_expandido": dp_dir,
              "erro_relativo_resposta_forma_expandida_banda_passante": err_dir,
              "desvio_polos_coef_7_algarismos_forma_expandida": dp_dir_q,
              "desvio_polos_coef_7_algarismos_secoes": dp_sos_q,
              "polos_instaveis_forma_expandida_7_algarismos": int(np.sum(np.abs(np.roots(arred(a))) >= 1))}

        for i, (sec, linha) in enumerate(zip(secoes, sos), 1):
            ordem = 2 if linha[5] != 0 or linha[2] != 0 else 1
            linhas_sos.append({"filtro": ROTULOS[chave], "secao": i, "ordem": ordem,
                               "b0": linha[0], "b1": linha[1], "b2": linha[2],
                               "a1": linha[4], "a2": linha[5]})
            zi, pi_ = dz.raizes_sos(linha[None, :])
            pp = pi_[np.argmax(pi_.imag)] if len(pi_) else np.nan
            zz = zi[np.argmax(zi.imag)] if len(zi) else None
            linhas_pz.append({
                "filtro": ROTULOS[chave], "secao": i, "raio_polo": round(float(abs(pp)), 8),
                "f_polo_hz": round(float(abs(np.angle(pp))) * fs / (2 * np.pi), 3),
                "dist_polo_z1": round(float(abs(1 - pp)), 6),
                "raio_zero": round(float(abs(zz)), 10) if zz is not None else np.nan,
                "f_zero_hz": round(float(abs(np.angle(zz))) * fs / (2 * np.pi), 3) if zz is not None else np.nan,
            })
        for i in range(max(len(a), len(b))):
            linhas_dir.append({"filtro": ROTULOS[chave], "k": i,
                               "b_k": b[i] if i < len(b) else 0.0, "a_k": a[i] if i < len(a) else 0.0})
        saida[chave] = {
            "tipo": f3["tipo"], "aproximacao": f3["aproximacao"], "origem": "H'_a(s) da Fase 3 (pré-distorcido)",
            "sos": sos.tolist(), "ganho": g,
            "zeros": {"re": np.real(zd).tolist(), "im": np.imag(zd).tolist()},
            "polos": {"re": np.real(pd_).tolist(), "im": np.imag(pd_).tolist()}, "ganho_zpk": kd,
            "polinomio_b": b.tolist(), "polinomio_a": a.tolist(), "dados_para_c1": c1,
        }

    df_sos, df_pz = pd.DataFrame(linhas_sos), pd.DataFrame(linhas_pz)
    df_dir, df_conf = pd.DataFrame(linhas_dir), pd.DataFrame(linhas_conf)
    for df, nome in ((df_sos, "tab_e4_coeficientes_sos"), (df_pz, "tab_e4_polos_zeros_z"),
                     (df_dir, "tab_e4_coeficientes_forma_direta"), (df_conf, "tab_e4_conferencia_referencia")):
        arquivos.append(tabelas.salvar_tabela_csv(df, nome))
    if not df_conf["atende"].all():
        raise RuntimeError("Conferência com a referência falhou:\n" + tabelas.para_markdown(df_conf[~df_conf["atende"]]))

    # ------------------------------------------------------------- figura
    graficos.configurar_estilo_ieee()
    fig, eixos = plt.subplots(2, 2, figsize=(graficos.LARGURA_COLUNA_IN, 3.6))
    th = np.linspace(0, 2 * np.pi, 1000)
    for lin, chave in enumerate(saida):
        zd = np.array(saida[chave]["zeros"]["re"]) + 1j * np.array(saida[chave]["zeros"]["im"])
        pd_ = np.array(saida[chave]["polos"]["re"]) + 1j * np.array(saida[chave]["polos"]["im"])
        detalhe = ((0.74, 1.04), (-0.30, 0.30)) if chave == "pb_tuba" else ((0.90, 1.02), (-0.16, 0.16))
        for col, (xl, yl) in enumerate((((-1.15, 1.15), (-1.15, 1.15)), detalhe)):
            eixo = eixos[lin, col]
            eixo.plot(np.cos(th), np.sin(th), color="0.6", lw=0.5)
            eixo.plot(pd_.real, pd_.imag, "x", color="black", ms=3.5, mew=0.6)
            eixo.plot(zd.real, zd.imag, "o", mfc="none", color="black", ms=3.5, mew=0.6)
            eixo.set_xlim(*xl)
            eixo.set_ylim(*yl)
            eixo.set_aspect("equal")
            eixo.set_xlabel("Re{z}")
            if col == 0:
                eixo.set_ylabel("Im{z}")
            letra = "abcd"[2 * lin + col]
            eixo.set_title(f"({letra}) {ROTULOS[chave].split(' (')[0]}" + (" — detalhe" if col else ""),
                           loc="left")
    fig.tight_layout()
    arquivos += graficos.salvar_figura(fig, "fig_e4_polos_zeros_z")

    # ------------------------------------------------------------ gravação
    deducao_json = {"gerado_em": datetime.now().isoformat(timespec="seconds"),
                    "transformacao": "s = K (1 - z^-1)/(1 + z^-1), K = 2/T = 2 fs",
                    "secao_analogica_2a_ordem": "H(s) = (B2 s^2 + B1 s + B0)/(A2 s^2 + A1 s + A0)",
                    "secao_analogica_1a_ordem": "H(s) = (B1 s + B0)/(A1 s + A0)",
                    "latex": ded["latex"]}
    d1 = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e4a_deducao_simbolica.json")
    d1.write_text(json.dumps(deducao_json, indent=2, ensure_ascii=False), encoding="utf-8")
    d2 = io_audio.garantir_caminho_gravacao(config.DIR_INTERMEDIARIOS / "e4a_filtros_digitais.json")
    d2.write_text(json.dumps({"gerado_em": datetime.now().isoformat(timespec="seconds"), "fs_hz": fs,
                              "convencao": "H(z) = ganho * prod (b0 + b1 z^-1 + b2 z^-2)/(1 + a1 z^-1 + a2 z^-2); "
                                           "linhas sos = [b0, b1, b2, 1, a1, a2]",
                              "invariancia_ao_impulso": invariancia, "filtros": saida},
                             indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    arquivos += [d1, d2]

    io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
    print("Integridade final: OK\n")
    print("Invariância ao impulso:", json.dumps(invariancia, ensure_ascii=False))
    print("\nPré-distorção:\n" + tabelas.para_markdown(df_metodo))
    print("\nDedução simbólica:")
    for k_, v in ded["latex"].items():
        print(f"  {k_}: {v}")
    pd.set_option("display.precision", 12)
    print("\nCoeficientes (SOS):\n" + df_sos.to_string(index=False))
    print("\nPolos e zeros:\n" + tabelas.para_markdown(df_pz))
    print("\nForma direta:\n" + df_dir.to_string(index=False))
    print("\nConferência:\n" + df_conf.to_string(index=False))
    print("\nDados para C1:")
    for c, v in saida.items():
        print(" ", c, json.dumps(v["dados_para_c1"]))
    print("\nArquivos gerados:")
    for q in arquivos:
        print("  ", Path(q).relative_to(config.RAIZ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
