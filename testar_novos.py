"""Testes sem modelo: pgvector x numpy (vetores aleatórios) e métricas (dados fictícios)."""
import numpy as np
import buscar_pgvector as pg
from avaliar_geracao import medir

r = np.random.default_rng(0)
V = r.normal(size=(1093, 384)).astype("float32"); V /= np.linalg.norm(V, axis=1, keepdims=True)
corpus = [{"id": f"T art. {i}", "lei": "T", "texto": "x"} for i in range(len(V))]
con = pg.conectar(); pg.indexar(con, corpus, V, tabela="rag_teste")
iguais = 0
for _ in range(50):
    q = r.normal(size=384).astype("float32"); q /= np.linalg.norm(q)
    esperado = [corpus[i]["id"] for i in np.argsort(V @ q)[::-1][:10]]
    iguais += esperado == [i for i, _ in pg.vizinhos(con, q, 10, tabela="rag_teste")]
con.execute("DROP TABLE rag_teste")
assert iguais == 50, iguais
print("pgvector = numpy em", iguais, "de 50 consultas")

f = [{"id": "CDC art. 49", "texto": "O consumidor pode desistir do contrato no prazo de sete dias."}]
m = medir([
    {"gabarito": "CDC art. 49", "fontes": f, "resposta": "O consumidor pode desistir do contrato em sete dias (CDC art. 49)."},
    {"gabarito": None, "fontes": f, "resposta": "Os trechos consultados não respondem a essa pergunta."},
    {"gabarito": None, "fontes": f, "resposta": "A alíquota aplicável seria quinze por cento segundo tabela vigente (CLT art. 9)."},
])
assert m["recusa_correta_sem_resposta"] == 0.5 and m["citacoes_fora_das_fontes"] == 0.5
assert m["cita_o_artigo_certo_quando_recuperado"] == 1.0
print("métricas ok")
