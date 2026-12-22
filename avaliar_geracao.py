# -*- coding: utf-8 -*-
"""Avalia as RESPOSTAS do RAG: citação, fundamentação e abstenção.

    python avaliar_geracao.py --gerar        # chama o modelo (precisa da chave no .env)
    python avaliar_geracao.py                # reavalia resultados/respostas.json

Métricas automáticas. Elas medem rastreabilidade até a fonte, não correção jurídica.
"""
import argparse
import json
import os
import re

from ancoragem import verificar

ARQUIVO = "resultados/respostas.json"
RECUSA = "os trechos consultados não respondem a essa pergunta"
CITACAO = re.compile(r"\b(LGPD|CDC|CLT),?\s+art\.?\s*(\d+(?:-[A-Z])?)", re.IGNORECASE)


def medir(itens, limiar=0.70):
    """itens: {pergunta, gabarito|None, fontes: [{id, texto}], resposta}"""
    com = [i for i in itens if i.get("gabarito")]
    sem = [i for i in itens if not i.get("gabarito")]
    recusou = lambda i: RECUSA in i["resposta"].lower()
    respondidas = [i for i in itens if not recusou(i)]
    citadas = fora = sem_citacao = frases = frases_soltas = 0
    for i in respondidas:
        ids = {f["id"] for f in i["fontes"]}
        achadas = {f"{lei.upper()} art. {n}" for lei, n in CITACAO.findall(i["resposta"])}
        sem_citacao += not achadas
        citadas += len(achadas)
        fora += len(achadas - ids)
        texto = CITACAO.sub("", i["resposta"])
        v = verificar(texto, [f["texto"] for f in i["fontes"]], limiar=limiar,
                      checar_citacoes=False)
        frases += v.frases_avaliadas
        frases_soltas += len(v.frases_sem_ancora)
    frac = lambda a, b: round(a / b, 3) if b else None
    achou = [i for i in com if i["gabarito"] in {f["id"] for f in i["fontes"]}]
    return {
        "perguntas_com_resposta": len(com),
        "perguntas_sem_resposta": len(sem),
        "artigo_certo_recuperado": frac(len(achou), len(com)),
        "cita_o_artigo_certo_quando_recuperado": frac(sum(
            i["gabarito"] in {f"{l.upper()} art. {n}" for l, n in CITACAO.findall(i["resposta"])}
            for i in achou), len(achou)),
        "recusa_correta_sem_resposta": frac(sum(map(recusou, sem)), len(sem)),
        "recusa_indevida_com_artigo_certo": frac(sum(map(recusou, achou)), len(achou)),
        "citacoes_fora_das_fontes": frac(fora, citadas),
        "respostas_sem_citacao": frac(sem_citacao, len(respondidas)),
        "frases_sem_apoio_lexical": frac(frases_soltas, frases),
    }


def gerar(k=5):
    import buscar
    import gerar_resposta as g
    g.carregar_env()
    corpus = buscar.carregar_corpus()
    por_id = {d["id"]: d for d in corpus}
    modelo = os.getenv("MODELO_EMBEDDING") or buscar.MODELO_PADRAO
    if os.getenv("DATABASE_URL"):
        import buscar_pgvector as pg
        motor = pg.DensoPgvector(pg.conectar(), modelo)
    else:
        pd, pp = buscar.prefixos_de(modelo)
        motor = buscar.Denso(corpus, modelo=modelo, cache="dados/vetores.npy",
                             prefixo_doc=pd, prefixo_pergunta=pp)
    perguntas = [q for arq in ("dados/perguntas.json", "dados/perguntas_sem_resposta.json")
                 for q in json.load(open(arq, encoding="utf-8"))]
    itens = []
    for q in perguntas:
        achados = [(por_id[i], s) for i, s in motor.buscar(q["pergunta"], k=k)]
        sistema, usuario = g.montar_prompt(q["pergunta"], achados)
        # guarda só os trechos que couberam no contexto enviado ao modelo
        fontes = [{"id": d["id"], "texto": d["texto"]} for d, _ in achados
                  if f"[{d['id']}]" in usuario]
        itens.append({"pergunta": q["pergunta"], "gabarito": q.get("gabarito"),
                      "fontes": fontes, "resposta": g.chamar_modelo(sistema, usuario)})
    os.makedirs("resultados", exist_ok=True)
    json.dump(itens, open(ARQUIVO, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gerar", action="store_true")
    if p.parse_args().gerar:
        gerar()
    print(json.dumps(medir(json.load(open(ARQUIVO, encoding="utf-8"))),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
