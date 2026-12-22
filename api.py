"""API de busca com perfis de acesso.

Perfis: cliente < advogado < administrador. Cada chave vem de uma variável de
ambiente (CHAVE_CLIENTE, CHAVE_ADVOGADO, CHAVE_ADMINISTRADOR) e vai no
cabeçalho X-API-Key. Perfil sem chave definida fica desativado.

    uvicorn api:criar_app --factory
"""
import hashlib
import hmac
import logging
import os
from collections import deque
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import crm

NIVEL = {"cliente": 1, "advogado": 2, "administrador": 3}
log = logging.getLogger("api")


class Pergunta(BaseModel):
    pergunta: str = Field(min_length=5, max_length=500)
    k: int = Field(default=5, ge=1, le=10)
    registrar_no_crm: bool = False


def _buscador_padrao():
    import buscar
    corpus = buscar.carregar_corpus()
    pd, pp = buscar.prefixos_de(buscar.MODELO_PADRAO)
    return corpus, buscar.Denso(corpus, cache="dados/vetores.npy",
                                prefixo_doc=pd, prefixo_pergunta=pp)


def criar_app(corpus=None, buscador=None):
    if buscador is None:
        corpus, buscador = _buscador_padrao()
    artigos = {d["id"]: d["texto"] for d in corpus}
    # Trilha em memória, sem o texto da pergunta (minimização, LGPD art. 6º, III).
    auditoria = deque(maxlen=500)
    app = FastAPI(title="RAG jurídico")

    def exigir(minimo):
        def verificar(x_api_key: str = Header(default="")):
            recebida = hashlib.sha256(x_api_key.encode()).digest()
            for perfil in NIVEL:
                chave = os.getenv(f"CHAVE_{perfil.upper()}")
                if chave and hmac.compare_digest(
                        recebida, hashlib.sha256(chave.encode()).digest()):
                    if NIVEL[perfil] < NIVEL[minimo]:
                        raise HTTPException(403, "perfil sem permissão")
                    return perfil
            raise HTTPException(401, "chave ausente ou inválida")
        return verificar

    def anotar(perfil, acao):
        auditoria.append({"quando": datetime.now(timezone.utc).isoformat(),
                          "perfil": perfil, "acao": acao})

    @app.get("/saude")
    def saude():
        if not artigos:
            raise HTTPException(503, "corpus vazio")
        return {"status": "ok", "artigos": len(artigos)}

    @app.post("/buscar")
    def buscar_artigos(p: Pergunta, perfil: str = Depends(exigir("cliente"))):
        anotar(perfil, "buscar")
        achados = [{"id": i, "pontos": round(s, 4), "texto": artigos[i]}
                   for i, s in buscador.buscar(p.pergunta, k=p.k)]
        resposta = {"artigos": achados}
        if p.registrar_no_crm:
            try:
                resposta["crm_id"] = crm.registrar(p.pergunta,
                                                   [a["id"] for a in achados])
            except Exception:
                # A busca não pode cair porque o CRM caiu.
                log.exception("falha ao registrar no CRM")
                resposta["crm_id"] = None
        return resposta

    @app.get("/artigos/{artigo_id}")
    def artigo(artigo_id: str, perfil: str = Depends(exigir("advogado"))):
        anotar(perfil, "artigo")
        if artigo_id not in artigos:
            raise HTTPException(404, "artigo não encontrado")
        return {"id": artigo_id, "texto": artigos[artigo_id]}

    @app.get("/auditoria")
    def trilha(perfil: str = Depends(exigir("administrador"))):
        return list(auditoria)

    return app
