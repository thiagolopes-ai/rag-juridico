"""Registra o atendimento como ticket no HubSpot.

Precisa de HUBSPOT_TOKEN (token de app privado, escopo "tickets"). Os IDs do
funil variam por conta: confira em GET /crm/v3/pipelines/tickets.
"""
import os

import httpx

URL = "https://api.hubapi.com/crm/v3/objects/tickets"


def registrar(pergunta, artigos, cliente=None):
    token = os.getenv("HUBSPOT_TOKEN")
    if not token:
        raise RuntimeError("HUBSPOT_TOKEN não definido")
    corpo = {"properties": {
        "subject": "Atendimento pelo RAG jurídico",
        "content": f"Pergunta: {pergunta}\nArtigos sugeridos: {', '.join(artigos)}",
        "hs_pipeline": os.getenv("HUBSPOT_PIPELINE", "0"),
        "hs_pipeline_stage": os.getenv("HUBSPOT_ETAPA", "1"),
    }}
    with (cliente or httpx.Client(timeout=10)) as c:
        r = c.post(URL, json=corpo, headers={"Authorization": f"Bearer {token}"})
        r.raise_for_status()
        return r.json()["id"]
