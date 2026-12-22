# -*- coding: utf-8 -*-
"""
preparar_corpus.py — Baixa leis do Planalto e segmenta em artigos.

A decisão de chunking aqui não é técnica, é jurídica: o artigo é a unidade
natural de sentido de uma lei. Cortar a cada N caracteres separa o caput dos
seus incisos e produz trechos que, isolados, mudam de significado.

O efeito dessa escolha está medido em experimentos.py, e é grande: 0,57
contra 0,33 de recall@5. Ver README.
"""

import argparse
import json
import os
import re
import urllib.request
from html.parser import HTMLParser

LEIS = {
    "LGPD": ("Lei 13.709/2018 — Lei Geral de Proteção de Dados",
             "https://www.planalto.gov.br/ccivil_03/_ato2015-2018/2018/lei/l13709.htm"),
    "CDC": ("Lei 8.078/1990 — Código de Defesa do Consumidor",
            "https://www.planalto.gov.br/ccivil_03/leis/l8078compilado.htm"),
    "CLT": ("Decreto-Lei 5.452/1943 — Consolidação das Leis do Trabalho",
            "https://www.planalto.gov.br/ccivil_03/decreto-lei/del5452.htm"),
}

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"}

# "Art. 5º", "Art. 20.", "Art. 7o", "Art. 468"
INICIO_ARTIGO = re.compile(r"(?=\bArt\.\s*\d+)")
# A letra só vale colada ao número ("58-A", "5o-A"): em "Art. 58 - A duração",
# o "A" é a primeira palavra do artigo, não um sufixo.
NUMERO = re.compile(r"^Art\.\s*(\d+)(?:\s?[º°o])?(?:[-–]([A-Z])(?![A-Za-zÀ-ÿ]))?")
# Marcadores de revogação e vetos que poluem o texto consolidado
LIXO = re.compile(r"\((?:Revogad[oa]|Vetado|Vide|Incluíd[oa] pela|Redação dada|"
                  r"Renumerado|Parágrafo único revogado)[^)]*\)", re.IGNORECASE)


def baixar(url, destino, timeout=120):
    if os.path.exists(destino):
        return open(destino, "rb").read()
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        bruto = r.read()
    os.makedirs(os.path.dirname(destino) or ".", exist_ok=True)
    open(destino, "wb").write(bruto)
    return bruto


class _SemRiscado(HTMLParser):
    """Descarta o texto revogado, que o Planalto mantém na página riscado."""
    TAGS = {"strike", "s", "del"}
    VAZIAS = {"br", "img", "hr", "meta", "link", "input"}

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.saida, self.pilha = [], []  # pilha: (tag, riscada)

    def _riscado(self):
        return any(r for _, r in self.pilha)

    def handle_starttag(self, tag, attrs):
        if tag not in self.VAZIAS:
            estilo = (dict(attrs).get("style") or "").lower()
            self.pilha.append((tag, tag in self.TAGS or "line-through" in estilo))
        if not self._riscado():
            self.saida.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        riscado = self._riscado()
        for i in range(len(self.pilha) - 1, -1, -1):
            if self.pilha[i][0] == tag:
                # </p> não fecha um riscado aberto dentro dele por engano do HTML
                del self.pilha[i]
                break
        if not riscado:
            self.saida.append(f"</{tag}>")

    def handle_data(self, d):
        if not self._riscado():
            self.saida.append(d)

    def handle_entityref(self, n):
        self.handle_data(f"&{n};")

    def handle_charref(self, n):
        self.handle_data(f"&#{n};")


def remover_riscado(s):
    p = _SemRiscado()
    p.feed(s)
    p.close()
    return "".join(p.saida)


def html_para_texto(bruto):
    try:
        s = bruto.decode("utf-8")
    except UnicodeDecodeError:
        s = bruto.decode("latin-1")
    s = remover_riscado(s)
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?i)</p\s*>", "\n", s)
    s = re.sub(r"(?i)<br\s*/?>", "\n", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    s = (s.replace("&nbsp;", " ").replace("&aacute;", "á").replace("&eacute;", "é")
           .replace("&amp;", "&").replace("&ordm;", "º").replace("&sect;", "§")
           .replace("&quot;", '"').replace("&#39;", "'"))
    s = re.sub(r"[ \t\xa0]+", " ", s)
    return re.sub(r"\n\s*\n+", "\n\n", s)


def segmentar(texto, sigla, fonte):
    """Divide em artigos. Cada artigo carrega caput, parágrafos e incisos."""
    partes = INICIO_ARTIGO.split(texto)
    artigos, vistos = [], set()
    for p in partes:
        m = NUMERO.match(p.strip())
        if not m:
            continue
        base, letra = m.group(1), m.group(2)
        num = f"{base}-{letra}" if letra else base
        corpo = LIXO.sub("", p).strip()
        corpo = re.sub(r"\s+", " ", corpo)
        if len(corpo) < 60:
            continue
        chave = (sigla, num)
        if chave in vistos:      # textos consolidados repetem artigos revogados
            continue
        vistos.add(chave)
        artigos.append({
            "id": f"{sigla} art. {num}",
            "lei": sigla,
            "fonte": fonte,
            "artigo": int(base),
            "texto": corpo[:4000],
        })
    return artigos


def janela_fixa(artigos, tamanho=800, sobreposicao=150):
    """Chunking alternativo, ignorando a estrutura da lei. Usado só na comparação."""
    pedacos = []
    for lei in sorted({a["lei"] for a in artigos}):
        inteiro = " ".join(a["texto"] for a in artigos if a["lei"] == lei)
        i = 0
        while i < len(inteiro):
            trecho = inteiro[i:i + tamanho]
            if len(trecho) > 100:
                pedacos.append({"id": f"{lei} janela {len(pedacos)}", "lei": lei,
                                "fonte": "", "artigo": None, "texto": trecho})
            i += tamanho - sobreposicao
    return pedacos


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--saida", default="dados/corpus.json")
    p.add_argument("--cache", default="dados")
    args = p.parse_args()

    todos = []
    for sigla, (fonte, url) in LEIS.items():
        bruto = baixar(url, os.path.join(args.cache, f"{sigla.lower()}.html"))
        artigos = segmentar(html_para_texto(bruto), sigla, fonte)
        print(f"{sigla}: {len(artigos)} artigos")
        todos.extend(artigos)

    os.makedirs(os.path.dirname(args.saida) or ".", exist_ok=True)
    json.dump(todos, open(args.saida, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    tam = sorted(len(a["texto"]) for a in todos)
    print(f"\ntotal: {len(todos)} artigos em {args.saida}")
    print(f"tamanho: mediana {tam[len(tam)//2]}  min {tam[0]}  max {tam[-1]} caracteres")


if __name__ == "__main__":
    main()
