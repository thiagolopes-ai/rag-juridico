# -*- coding: utf-8 -*-
"""
gerar_resposta.py — Monta o contexto, chama o modelo e devolve resposta com citação.

Duas decisões de projeto estão aqui:

1. A resposta SEMPRE cita o artigo. Em domínio jurídico, resposta sem fonte
   é inútil: ninguém peticiona com base em algo que não pode conferir.

2. O prompt obriga a recusar quando o contexto não sustenta a resposta. Esse
   é o guard-rail que sobrou depois que a medição mostrou que limiar de
   similaridade não separa pergunta respondível de impossível (ver README).

Nenhuma chave de API fica no código. Preencha o .env a partir do .env.example.

Uso:
    python gerar_resposta.py "Tenho quanto tempo para devolver uma compra online?"
    python gerar_resposta.py --so-recuperar "..."   # sem chamar o modelo
"""

import argparse
import os
import textwrap

SISTEMA = """Você é um assistente jurídico que responde EXCLUSIVAMENTE com base nos trechos de lei fornecidos.

Regras que você não pode quebrar:
1. Use apenas o que está nos trechos. Não recorra a conhecimento próprio sobre direito brasileiro.
2. Cite o artigo em que baseou cada afirmação, no formato (LGPD art. 18).
3. Se os trechos não contiverem a resposta, escreva exatamente: "Os trechos consultados não respondem a essa pergunta." Não tente adivinhar nem oferecer uma resposta aproximada.
4. Se os trechos responderem apenas em parte, responda a parte coberta e diga explicitamente o que ficou de fora.
5. Escreva em português do Brasil, em linguagem clara para quem não é advogado.
6. Não dê conselho jurídico sobre o caso concreto da pessoa. Explique o que a lei diz."""

MOLDE = """Trechos de lei recuperados:

{contexto}

---

Pergunta: {pergunta}"""


def montar_contexto(trechos, limite_caracteres=6000):
    """Concatena os trechos recuperados, respeitando um teto de contexto."""
    partes, total = [], 0
    for doc, _pontuacao in trechos:
        bloco = f"[{doc['id']}] ({doc['fonte']})\n{doc['texto']}"
        if total + len(bloco) > limite_caracteres:
            break
        partes.append(bloco)
        total += len(bloco)
    return "\n\n".join(partes)


def montar_prompt(pergunta, trechos):
    return SISTEMA, MOLDE.format(contexto=montar_contexto(trechos), pergunta=pergunta)


def chamar_modelo(sistema, usuario):
    """Chama o provedor configurado em PROVEDOR (anthropic ou openai).

    Isolado numa função só para trocar de provedor sem tocar no resto.
    """
    provedor = os.getenv("PROVEDOR", "anthropic").lower()

    if provedor == "anthropic":
        import anthropic
        cliente = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        r = cliente.messages.create(
            model=os.getenv("MODELO_LLM") or "claude-sonnet-5-6",
            max_tokens=1000,
            system=sistema,
            messages=[{"role": "user", "content": usuario}],
        )
        return "".join(b.text for b in r.content if b.type == "text")

    if provedor == "openai":
        from openai import OpenAI
        cliente = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        r = cliente.chat.completions.create(
            model=os.getenv("MODELO_LLM") or "gpt-4o-mini",
            messages=[{"role": "system", "content": sistema},
                      {"role": "user", "content": usuario}],
        )
        return r.choices[0].message.content

    raise SystemExit(f"PROVEDOR desconhecido: {provedor}. Use anthropic ou openai.")


def carregar_env(caminho=".env"):
    if not os.path.exists(caminho):
        return
    for linha in open(caminho, encoding="utf-8"):
        linha = linha.strip()
        if linha and not linha.startswith("#") and "=" in linha:
            chave, valor = linha.split("=", 1)
            if valor.strip():
                os.environ.setdefault(chave.strip(), valor.strip())


def responder(pergunta, k=5, so_recuperar=False, modelo_embedding=None):
    import buscar
    corpus = buscar.carregar_corpus()
    modelo = modelo_embedding or os.getenv("MODELO_EMBEDDING") or buscar.MODELO_PADRAO
    pd, pp = buscar.prefixos_de(modelo)
    denso = buscar.Denso(corpus, modelo=modelo, cache="dados/vetores.npy",
                         prefixo_doc=pd, prefixo_pergunta=pp)

    por_id = {d["id"]: d for d in corpus}
    achados = [(por_id[doc_id], p) for doc_id, p in denso.buscar(pergunta, k=k)]

    if so_recuperar:
        return {"pergunta": pergunta, "trechos": [
            {"id": d["id"], "pontuacao": round(p, 3), "trecho": d["texto"][:300]}
            for d, p in achados]}

    sistema, usuario = montar_prompt(pergunta, achados)
    return {"pergunta": pergunta,
            "fontes": [d["id"] for d, _ in achados],
            "resposta": chamar_modelo(sistema, usuario)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pergunta")
    p.add_argument("-k", type=int, default=5, help="quantos trechos enviar ao modelo")
    p.add_argument("--so-recuperar", action="store_true",
                   help="mostra os trechos recuperados sem chamar o LLM")
    p.add_argument("--modelo-embedding", default=None)
    args = p.parse_args()

    carregar_env()
    r = responder(args.pergunta, k=args.k, so_recuperar=args.so_recuperar,
                  modelo_embedding=args.modelo_embedding)

    if args.so_recuperar:
        for t in r["trechos"]:
            print(f"\n[{t['id']}]  similaridade {t['pontuacao']}")
            print(textwrap.fill(t["trecho"], 90))
        return

    print(r["resposta"])
    print("\nFontes consultadas:", ", ".join(r["fontes"]))


if __name__ == "__main__":
    main()
