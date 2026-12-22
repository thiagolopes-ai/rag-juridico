# -*- coding: utf-8 -*-
"""Busca semântica com os vetores guardados em banco vetorial (Postgres + pgvector).

Mesma interface de buscar.Denso. A conexão vem de DATABASE_URL (Postgres local
ou Supabase). Uso:

    python buscar_pgvector.py --indexar     # grava o corpus e os vetores
    python buscar_pgvector.py --avaliar     # recall e MRR pelo banco
"""
import argparse
import os

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

import buscar

TABELA = "rag_artigos"


def conectar(url=None):
    con = psycopg.connect(url or os.environ["DATABASE_URL"], autocommit=True)
    con.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(con)
    return con


def indexar(con, corpus, vetores, tabela=TABELA):
    dim = int(vetores.shape[1])
    with con.transaction():
        con.execute(f"DROP TABLE IF EXISTS {tabela}")
        con.execute(f"""CREATE TABLE {tabela} (
            id text PRIMARY KEY, lei text NOT NULL, texto text NOT NULL,
            embedding vector({dim}) NOT NULL)""")
        # no Supabase, tabela sem RLS fica exposta pela API
        con.execute(f"ALTER TABLE {tabela} ENABLE ROW LEVEL SECURITY")
        with con.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {tabela} VALUES (%s, %s, %s, %s)",
                [(d["id"], d["lei"], d["texto"], np.asarray(v, dtype=np.float32))
                 for d, v in zip(corpus, vetores)])


def vizinhos(con, vetor, k=10, tabela=TABELA):
    """Busca exata por cosseno (com ~1.100 artigos, índice aproximado não é preciso)."""
    v = np.asarray(vetor, dtype=np.float32)
    return [(i, float(s)) for i, s in con.execute(
        f"SELECT id, 1 - (embedding <=> %s) FROM {tabela} ORDER BY embedding <=> %s LIMIT %s",
        (v, v, k))]


class DensoPgvector:
    nome = "Embeddings (pgvector)"

    def __init__(self, con, modelo=buscar.MODELO_PADRAO):
        from sentence_transformers import SentenceTransformer
        self.con = con
        _, self.prefixo = buscar.prefixos_de(modelo)
        self.modelo = SentenceTransformer(modelo, device="cpu")

    def buscar(self, pergunta, k=10):
        v = self.modelo.encode([self.prefixo + pergunta], normalize_embeddings=True)[0]
        return vizinhos(self.con, v, k)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--indexar", action="store_true")
    p.add_argument("--avaliar", action="store_true")
    args = p.parse_args()
    con = conectar()
    if args.indexar:
        corpus = buscar.carregar_corpus()
        modelo = buscar.MODELO_PADRAO
        pd, pp = buscar.prefixos_de(modelo)
        denso = buscar.Denso(corpus, modelo=modelo, cache="dados/vetores.npy",
                             prefixo_doc=pd, prefixo_pergunta=pp)
        indexar(con, corpus, denso.vetores)
        print(f"{len(corpus)} artigos indexados")
    if args.avaliar:
        import avaliar
        motor = DensoPgvector(con)
        r = avaliar.avaliar(motor, avaliar.carregar_perguntas())
        print(avaliar.formatar({motor.nome: r}))


if __name__ == "__main__":
    main()
