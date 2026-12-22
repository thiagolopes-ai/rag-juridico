# -*- coding: utf-8 -*-
"""
buscar.py — Três estratégias de recuperação para o RAG jurídico.

  BM25    — busca léxica. Acha o que casa por palavra.
  Denso   — embeddings multilíngues. Acha o que casa por sentido.
  Híbrido — funde os dois por Reciprocal Rank Fusion.

A pergunta que este módulo existe para responder: qual das três recupera o
artigo certo com mais frequência? Sem isso, o resto do RAG é chute.
"""

import json
import os
import re
import unicodedata

import numpy as np

MODELO_PADRAO = os.getenv("MODELO_EMBEDDING", "intfloat/multilingual-e5-small")

# Stopwords do português. Mantidas fora do BM25 para o ranking não ser dominado
# por artigos e preposições, que são metade de qualquer frase jurídica.
STOP = set("""a o e é de do da em um uma os as dos das no na nos nas ao aos por para com sem sob
sobre entre que se seu sua seus suas ou como mais mas ja nao sim tambem ate quando onde qual quais
ser estar ter haver foi sao era eram sera serao tem havia pelo pela pelos pelas isso isto aquele
aquela este esta esse essa so apenas ainda porem contudo todavia entretanto assim entao portanto
qualquer cada todo toda todos todas outro outra outros outras mesmo mesma tal tais meu minha eu me
posso pode podem devo deve quanto quantos tenho direito lei art artigo""".split())


def normalizar(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9\s]", " ", texto)


def tokenizar(texto):
    return [t for t in normalizar(texto).split() if len(t) > 2 and t not in STOP]


class BM25:
    """Busca léxica."""
    nome = "BM25"

    def __init__(self, corpus):
        from rank_bm25 import BM25Okapi
        self.corpus = corpus
        self.indice = BM25Okapi([tokenizar(d["texto"]) for d in corpus])

    def buscar(self, pergunta, k=10):
        pontos = self.indice.get_scores(tokenizar(pergunta))
        ordem = np.argsort(pontos)[::-1][:k]
        return [(self.corpus[i]["id"], float(pontos[i])) for i in ordem]


class Denso:
    """Busca semântica por embeddings.

    Os prefixos importam. Modelos da família E5 são treinados para busca
    ASSIMÉTRICA e esperam "query: " na pergunta e "passage: " no documento.
    Sem os prefixos, o modelo trata os dois como texto do mesmo tipo e a
    recuperação piora — 0,35 cai para 0,28 de recall@1. Está medido no README.
    """
    nome = "Embeddings"

    def __init__(self, corpus, modelo=MODELO_PADRAO, cache=None,
                 prefixo_doc="", prefixo_pergunta=""):
        from sentence_transformers import SentenceTransformer
        self.corpus = corpus
        self.prefixo_pergunta = prefixo_pergunta
        self.modelo = SentenceTransformer(modelo, device="cpu")
        self.vetores = np.load(cache) if cache and os.path.exists(cache) else None
        # Cache de um corpus de outro tamanho trocaria artigo por artigo.
        if self.vetores is None or len(self.vetores) != len(corpus):
            self.vetores = self.modelo.encode(
                [prefixo_doc + d["texto"][:1500] for d in corpus], batch_size=16,
                normalize_embeddings=True, show_progress_bar=False)
            if cache:
                np.save(cache, self.vetores)

    def buscar(self, pergunta, k=10):
        v = self.modelo.encode([self.prefixo_pergunta + pergunta],
                               normalize_embeddings=True)[0]
        pontos = self.vetores @ v
        ordem = np.argsort(pontos)[::-1][:k]
        return [(self.corpus[i]["id"], float(pontos[i])) for i in ordem]


class Hibrido:
    """Reciprocal Rank Fusion entre léxico e semântico.

    RRF soma 1/(c + posição) de cada lista. É insensível à escala das
    pontuações, o que importa aqui: BM25 devolve valores sem teto e o
    cosseno vive entre -1 e 1. Normalizar os dois seria mais frágil.

    Ressalva medida: neste corpus o híbrido PIOROU o resultado, porque o
    BM25 é fraco demais e arrasta a fusão para baixo. Ver README.
    """
    nome = "Híbrido (RRF)"

    def __init__(self, bm25, denso, c=60):
        self.bm25, self.denso, self.c = bm25, denso, c

    def buscar(self, pergunta, k=10):
        pontos = {}
        for motor in (self.bm25, self.denso):
            for posicao, (doc_id, _) in enumerate(motor.buscar(pergunta, k=20)):
                pontos[doc_id] = pontos.get(doc_id, 0.0) + 1.0 / (self.c + posicao + 1)
        ordenado = sorted(pontos.items(), key=lambda x: -x[1])[:k]
        return [(doc_id, float(p)) for doc_id, p in ordenado]


def carregar_corpus(caminho="dados/corpus.json"):
    return json.load(open(caminho, encoding="utf-8"))


def prefixos_de(modelo):
    """E5 exige prefixos; modelos de paráfrase não usam."""
    if "e5" in str(modelo).lower():
        return "passage: ", "query: "
    return "", ""


def montar(corpus, modelo=None, cache_vetores="dados/vetores.npy"):
    modelo = modelo or MODELO_PADRAO
    pd, pp = prefixos_de(modelo)
    bm25 = BM25(corpus)
    denso = Denso(corpus, modelo=modelo, cache=cache_vetores,
                  prefixo_doc=pd, prefixo_pergunta=pp)
    return {m.nome: m for m in (bm25, denso, Hibrido(bm25, denso))}
