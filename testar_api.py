import os

import httpx
from fastapi.testclient import TestClient

import api
import crm

os.environ.update(CHAVE_CLIENTE="c", CHAVE_ADVOGADO="a", CHAVE_ADMINISTRADOR="adm")


class Falso:
    def buscar(self, pergunta, k=5):
        return [("CDC art. 49", 0.9)]


t = TestClient(api.criar_app([{"id": "CDC art. 49", "texto": "texto"}], Falso()))
h = lambda k: {"X-API-Key": k}
p = {"pergunta": "posso devolver a compra?"}

assert t.get("/saude").status_code == 200
assert t.post("/buscar", json=p).status_code == 401
assert t.post("/buscar", json=p, headers=h("errada")).status_code == 401
assert t.post("/buscar", json=p, headers=h("c")).json()["artigos"][0]["id"] == "CDC art. 49"
assert t.get("/artigos/CDC art. 49", headers=h("c")).status_code == 403
assert t.get("/artigos/CDC art. 49", headers=h("a")).status_code == 200
assert t.get("/auditoria", headers=h("a")).status_code == 403
trilha = t.get("/auditoria", headers=h("adm")).json()
assert trilha and "devolver" not in str(trilha)

# CRM fora do ar (ou sem token) não derruba a busca
os.environ.pop("HUBSPOT_TOKEN", None)
r = t.post("/buscar", json={**p, "registrar_no_crm": True}, headers=h("c"))
assert r.status_code == 200 and r.json()["crm_id"] is None

# formato do envio ao CRM, sem rede
os.environ["HUBSPOT_TOKEN"] = "falso"
visto = {}
def responde(req):
    visto["url"], visto["corpo"] = str(req.url), req.content.decode()
    return httpx.Response(201, json={"id": "123"})
assert crm.registrar("x", ["CDC art. 49"], httpx.Client(transport=httpx.MockTransport(responde))) == "123"
assert visto["url"] == crm.URL and "hs_pipeline_stage" in visto["corpo"]
print("api e crm ok")
