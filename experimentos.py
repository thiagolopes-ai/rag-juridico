# -*- coding: utf-8 -*-
"""
experimentos.py — Chunking e abstenção.

1. Chunking: segmentar por artigo contra janela fixa de N caracteres.
   Com janela fixa o gabarito deixa de ser um id exato, então o acerto é
   medido por contenção: o trecho recuperado contém o início do artigo certo?

2. Abstenção: um RAG que sempre responde é um RAG que inventa. Aqui medimos,
   com 10 perguntas que o corpus NÃO responde, qual limiar de similaridade
   separa "sei" de "não sei" — e quanto isso custa em perguntas legítimas.
   Resultado: não separa. Ver README.

Uso:
    python experimentos.py --o-que chunking --tamanhos 800
    python experimentos.py --o-que chunking --tamanhos 400 --so-janela
    python experimentos.py --o-que abstencao
"""

import argparse
import json
import os
import numpy as np


def carregar(caminho):
    return json.load(open(caminho, encoding="utf-8"))


def tabela(cab, linhas, al=None):
    al = al or ["---"] * len(cab)
    return "\n".join(["| " + " | ".join(cab) + " |", "|" + "|".join(al) + "|"] +
                     ["| " + " | ".join(str(c) for c in l) + " |" for l in linhas])


def exp_chunking(modelo, corpus, perguntas, tamanhos=(800,), incluir_artigo=True):
    """Compara artigo inteiro contra janela fixa."""
    import buscar
    from preparar_corpus import janela_fixa

    inicios = {a["id"]: a["texto"][:120] for a in corpus}
    pd, pp = buscar.prefixos_de(modelo)
    linhas = []

    if incluir_artigo:
        denso = buscar.Denso(corpus, modelo=modelo, cache="dados/vetores.npy",
                             prefixo_doc=pd, prefixo_pergunta=pp)
        acertos = sum(1 for q in perguntas
                      if q["gabarito"] in [i for i, _ in denso.buscar(q["pergunta"], 5)])
        linhas.append(["Por artigo (estrutura da lei)", len(corpus),
                       f"{acertos/len(perguntas):.2f}"])

    for t in tamanhos:
        pedacos = janela_fixa(corpus, tamanho=t, sobreposicao=int(t * 0.2))
        d = buscar.Denso(pedacos, modelo=modelo, cache=None,
                         prefixo_doc=pd, prefixo_pergunta=pp)
        acertos = 0
        for q in perguntas:
            ini = inicios[q["gabarito"]][:80]
            achou = any(ini in next(p["texto"] for p in pedacos if p["id"] == doc_id)
                        for doc_id, _ in d.buscar(q["pergunta"], 5))
            acertos += int(achou)
        linhas.append([f"Janela fixa de {t} caracteres", len(pedacos),
                       f"{acertos/len(perguntas):.2f}"])

    return tabela(["Estratégia de segmentação", "Trechos no índice", "recall@5"],
                  linhas, ["---", ":---:", ":---:"])


def exp_abstencao(motor, com_resposta, sem_resposta, limiares):
    """Mede o custo de calar a boca."""
    top_com = [motor.buscar(q["pergunta"], 1)[0][1] for q in com_resposta]
    top_sem = [motor.buscar(q["pergunta"], 1)[0][1] for q in sem_resposta]
    linhas = []
    for lim in limiares:
        responde_ok = sum(1 for s in top_com if s >= lim) / len(top_com)
        cala_ok = sum(1 for s in top_sem if s < lim) / len(top_sem)
        linhas.append([f"{lim:.2f}", f"{responde_ok:.2f}", f"{cala_ok:.2f}"])
    resumo = tabela(["Limiar de similaridade", "Responde quando deve", "Cala quando deve"],
                    linhas, ["---", ":---:", ":---:"])
    return resumo, {"com_resposta": top_com, "sem_resposta": top_sem}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default="intfloat/multilingual-e5-small")
    p.add_argument("--o-que", choices=["chunking", "abstencao"], required=True)
    p.add_argument("--saida", default="resultados")
    p.add_argument("--tamanhos", default="800")
    p.add_argument("--so-janela", action="store_true")
    args = p.parse_args()

    import buscar
    corpus = carregar("dados/corpus.json")
    perguntas = carregar("dados/perguntas.json")
    os.makedirs(args.saida, exist_ok=True)

    if args.o_que == "chunking":
        ts = tuple(int(x) for x in args.tamanhos.split(","))
        md = exp_chunking(args.modelo, corpus, perguntas, tamanhos=ts,
                          incluir_artigo=not args.so_janela)
        print(md)
        open(os.path.join(args.saida, f"chunking_{args.tamanhos}.md"),
             "w", encoding="utf-8").write(md)
        return

    sem = carregar("dados/perguntas_sem_resposta.json")
    pd, pp = buscar.prefixos_de(args.modelo)
    denso = buscar.Denso(corpus, modelo=args.modelo, cache="dados/vetores.npy",
                         prefixo_doc=pd, prefixo_pergunta=pp)
    md, dados = exp_abstencao(denso, perguntas, sem,
                              [0.75, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88])
    print(md)
    print(f"\nsimilaridade do topo — com resposta: mediana {np.median(dados['com_resposta']):.3f}"
          f" | sem resposta: mediana {np.median(dados['sem_resposta']):.3f}")
    open(os.path.join(args.saida, "abstencao.md"), "w", encoding="utf-8").write(md)
    json.dump(dados, open(os.path.join(args.saida, "abstencao.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
