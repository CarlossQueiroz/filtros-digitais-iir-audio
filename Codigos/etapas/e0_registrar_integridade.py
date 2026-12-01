"""Etapa 0 — Registro da integridade dos áudios originais.

Executado UMA vez, antes de qualquer leitura das amostras. Grava o SHA-256,
o tamanho e a data de cada arquivo original em
dados/parametros/integridade_originais.json. Se o registro já existir, o
script não o sobrescreve (apenas confere os arquivos contra ele).

Uso:  .venv/Scripts/python.exe codigo/etapas/e0_registrar_integridade.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # acesso a codigo/pds

from pds import config, io_audio  # noqa: E402


def main() -> int:
    caminhos = [config.caminho_original(k) for k in config.SINAIS]
    for c in caminhos:
        if not c.exists():
            print(f"ERRO: arquivo original não encontrado: {c}")
            return 1

    if config.ARQUIVO_INTEGRIDADE.exists():
        print("Registro já existe; conferindo os arquivos contra ele.")
        conferidos = io_audio.verificar_integridade(config.ARQUIVO_INTEGRIDADE)
        for nome, h in conferidos.items():
            print(f"  OK  {nome}  {h}")
        return 0

    registro = io_audio.registrar_integridade(caminhos, config.ARQUIVO_INTEGRIDADE)
    print(f"Registro criado: {config.ARQUIVO_INTEGRIDADE.relative_to(config.RAIZ)}")
    for nome, dados in registro["arquivos"].items():
        print(f"  {nome}: {dados['sha256']}  ({dados['tamanho_bytes']} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
