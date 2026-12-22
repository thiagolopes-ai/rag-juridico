# -*- coding: utf-8 -*-
"""Exporta, para cada pergunta, os trechos que iriam ao modelo (sem o gabarito)."""
import json, random
import buscar, buscar_pgvector as pg, gerar_resposta as g

corpus = {d["id"]: d for d in buscar.carregar_corpus()}
motor = pg.DensoPgvector(pg.conectar())
perguntas = [q for a in ("dados/perguntas.json", "dados/perguntas_sem_resposta.json")
             for q in json.load(open(a, encoding="utf-8"))]
random.Random(7).shuffle(perguntas)
itens = []
for n, q in enumerate(perguntas, 1):
    achados = [(corpus[i], s) for i, s in motor.buscar(q["pergunta"], k=5)]
    _, usuario = g.montar_prompt(q["pergunta"], achados)
    itens.append({"n": n, "pergunta": q["pergunta"], "gabarito": q.get("gabarito"),
                  "fontes": [{"id": d["id"], "texto": d["texto"]} for d, _ in achados
                             if f"[{d['id']}]" in usuario]})
json.dump(itens, open("resultados/contextos.json", "w", encoding="utf-8"), ensure_ascii=False)
