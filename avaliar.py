# -*- coding: utf-8 -*-
"""
avaliar.py — Mede a recuperação contra um gabarito conhecido.

Métricas:
  recall@k — em quantas perguntas o artigo correto aparece entre os k primeiros
  MRR      — média de 1/posição do artigo correto (1,0 = sempre em primeiro)

A escolha de medir recuperação, e não a resposta final, é deliberada: quando
um RAG erra, quase sempre é porque o trecho certo nunca chegou ao modelo.
Avaliar a resposta sem avaliar a recuperação esconde a causa.

Uso:
    python avaliar.py
    python avaliar.py --modelo sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 --cache dados/vetores_paraphrase.npy
    python avaliar.py --sem-prefixo --cache dados/vetores_sem_prefixo.npy
"""

import argparse
import json


def carregar_perguntas(caminho="dados/perguntas.json"):
    return json.load(open(caminho, encoding="utf-8"))


def avaliar(motor, perguntas, ks=(1, 3, 5, 10)):
    acertos = {k: 0 for k in ks}
    soma_rr = 0.0
    detalhes = []
    for item in perguntas:
        resultados = motor.buscar(item["pergunta"], k=max(ks))
        ids = [doc_id for doc_id, _ in resultados]
        posicao = ids.index(item["gabarito"]) + 1 if item["gabarito"] in ids else None
        for k in ks:
            if posicao and posicao <= k:
                acertos[k] += 1
        soma_rr += 1.0 / posicao if posicao else 0.0
        detalhes.append({"pergunta": item["pergunta"], "gabarito": item["gabarito"],
                         "posicao": posicao, "top3": ids[:3]})
    n = len(perguntas)
    return {"recall": {k: acertos[k] / n for k in ks}, "mrr": soma_rr / n,
            "n": n, "detalhes": detalhes}


def tabela(cab, linhas, al=None):
    al = al or ["---"] * len(cab)
    return "\n".join(["| " + " | ".join(cab) + " |", "|" + "|".join(al) + "|"] +
                     ["| " + " | ".join(str(c) for c in l) + " |" for l in linhas])


def formatar(resultados, ks=(1, 3, 5, 10)):
    linhas = []
    for nome, r in resultados.items():
        linhas.append([nome] + [f"{r['recall'][k]:.2f}" for k in ks] + [f"{r['mrr']:.3f}"])
    return tabela(["Estratégia"] + [f"recall@{k}" for k in ks] + ["MRR"],
                  linhas, ["---"] + [":---:"] * (len(ks) + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", default=None, help="caminho ou nome do modelo de embedding")
    p.add_argument("--sem-prefixo", action="store_true",
                   help="desliga os prefixos query:/passage: do E5, para medir o efeito deles")
    p.add_argument("--cache", default="dados/vetores.npy")
    p.add_argument("--saida", default="resultados/recuperacao.json")
    args = p.parse_args()

    import buscar
    if args.modelo:
        buscar.MODELO_PADRAO = args.modelo
    if args.sem_prefixo:
        buscar.prefixos_de = lambda m: ("", "")

    corpus = buscar.carregar_corpus()
    perguntas = carregar_perguntas()
    motores = buscar.montar(corpus, modelo=args.modelo, cache_vetores=args.cache)

    resultados = {nome: avaliar(m, perguntas) for nome, m in motores.items()}
    print(formatar(resultados))

    import os
    os.makedirs(os.path.dirname(args.saida) or ".", exist_ok=True)
    json.dump(resultados, open(args.saida, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nDetalhes em {args.saida}")


if __name__ == "__main__":
    main()
