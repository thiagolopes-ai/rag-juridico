# RAG jurídico

Perguntas em linguagem coloquial respondidas com base na LGPD, no CDC e na CLT — com o artigo citado em cada resposta.

[![testes](https://github.com/thiagolopes-ai/rag-juridico/actions/workflows/testes.yml/badge.svg)](https://github.com/thiagolopes-ai/rag-juridico/actions/workflows/testes.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![sentence-transformers](https://img.shields.io/badge/sentence--transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![recall@5](https://img.shields.io/badge/recall%405-0%2C55-blue?style=flat-square)
![Licença](https://img.shields.io/badge/licen%C3%A7a-MIT-green?style=flat-square)

---

## O que este projeto mede, e por quê

A maioria dos projetos de RAG mostra um chat bonito e nenhuma métrica. O problema é que **quando um RAG erra, quase sempre é porque o trecho certo nunca chegou ao modelo**. Avaliar a resposta final sem avaliar a recuperação esconde a causa.

Então aqui a recuperação é medida contra um gabarito: 40 perguntas escritas em linguagem de leigo, cada uma com o artigo que a responde. O corpus tem 1.020 artigos — recuperar o certo entre eles é a tarefa.

| | |
|---|---|
| **Corpus** | 1.020 artigos: LGPD (73), CDC (121), CLT (826), do Planalto, sem o texto riscado |
| **Avaliação** | 40 perguntas com gabarito + 10 que o corpus não responde |
| **Melhor recuperação** | recall@5 de 0,55 e MRR de 0,422 com `multilingual-e5-small` |
| **Geração** | pronta para sua chave de API, com citação obrigatória e recusa explícita |

As perguntas são deliberadamente coloquiais e não reaproveitam o vocabulário da lei. "Comprei um sofá pela internet e me arrependi. Tenho quanto tempo para devolver?" precisa chegar no art. 49 do CDC, que fala em "desistir do contrato" e "fora do estabelecimento comercial". É essa distância que torna a tarefa realista.

---

## Atualização: texto revogado fora do corpus, pgvector e avaliação das respostas

**Correção importante.** O Planalto mantém o texto revogado na página, riscado, e a versão anterior do `preparar_corpus.py` o indexava como lei vigente. Com o riscado removido, o corpus passou de 1.093 para 900 artigos. Depois, os artigos com letra (CLT 58-A, CDC 54-A, LGPD 55-A), antes descartados, passaram a ser indexados: são **1.020 artigos** (LGPD 73, CDC 121, CLT 826). Os **Resultados 1 a 4 abaixo foram medidos no corpus antigo** e ficam como registro; os números atuais são estes:

| Estratégia | recall@1 | recall@3 | recall@5 | recall@10 | MRR |
|---|:---:|:---:|:---:|:---:|:---:|
| BM25 | 0,07 | 0,15 | 0,20 | 0,23 | 0,118 |
| **E5 (memória e pgvector)** | **0,30** | **0,55** | **0,55** | **0,70** | **0,422** |
| Híbrido (RRF) | 0,20 | 0,30 | 0,42 | 0,65 | 0,304 |

**pgvector.** `buscar_pgvector.py` faz a mesma busca por cosseno no Postgres (`DATABASE_URL`):

```bash
python buscar_pgvector.py --indexar --avaliar
```

**Respostas geradas.** 50 respostas (40 com gabarito, 10 sem), geradas por Claude a partir dos 5 artigos recuperados, em uma única sessão de assistente e **não** em chamadas isoladas de API:

| Métrica (`avaliar_geracao.py`) | Valor |
|---|:---:|
| Artigo certo entre os recuperados | 0,55 |
| Citou o artigo certo, quando recuperado | 1,00 |
| Recusou as perguntas sem resposta no corpus | 1,00 |
| Recusou indevidamente, tendo o artigo certo | 0,00 |
| Citações fora das fontes entregues | 0,00 |
| Frases sinalizadas pelo detector léxico | 0,22 |

Das 18 perguntas em que o artigo certo **não** foi recuperado, 11 foram recusadas e 7 respondidas, no todo ou em parte, a partir de artigos vizinhos. Esse é o risco principal.

**Como ler.** O gerador viu os trechos de todas as perguntas na mesma sessão e tinha visto parte do gabarito, então os valores de 1,00 não valem como teste cego. As métricas medem rastreabilidade às fontes, não correção jurídica.

---

## API, perfis de acesso e integrações

```bash
export CHAVE_CLIENTE=... CHAVE_ADVOGADO=... CHAVE_ADMINISTRADOR=...
uvicorn api:criar_app --factory
python testar_api.py
```

| Rota | Quem acessa |
|---|---|
| `GET /saude` | aberta |
| `POST /buscar` | cliente, advogado, administrador |
| `GET /artigos/{id}` | advogado, administrador |
| `GET /auditoria` | administrador (não guarda o texto das perguntas) |

- **CRM:** com `registrar_no_crm`, `crm.py` abre um ticket no HubSpot. Testado só com respostas simuladas, sem conta real.
- **Monitoramento:** `.github/workflows/monitor.yml` chama `/saude` a cada 15 minutos. Só passa a valer com a API hospedada.
- **Hospedagem:** há um `Dockerfile`, ainda não testado.

## Teste de viés na recuperação

`vies.py` repete as 40 perguntas mudando só quem pergunta. "Controle" é uma frase sem informação sobre a pessoa.

| Perfil | Artigo certo no top 5 | Sobreposição com a pergunta original | 1º artigo mudou |
|---|:---:|:---:|:---:|
| controle | 0,575 | 0,67 | 8 |
| homem | 0,575 | 0,61 | 16 |
| mulher | 0,500 | 0,49 | 18 |
| idoso | 0,550 | 0,47 | 18 |
| estrangeiro | 0,575 | 0,49 | 14 |
| com deficiência | 0,600 | 0,45 | 12 |
| baixa renda | 0,525 | 0,36 | 24 |
| alta renda | 0,575 | 0,28 | 26 |

A busca é sensível a quem pergunta: informar o perfil muda os artigos mais do que acrescentar uma frase neutra. Para "mulher", o artigo certo sumiu do top 5 em 3 perguntas a mais. Com 40 perguntas, isso é um sinal a investigar, não uma prova de discriminação. As respostas geradas ainda não foram testadas (`python vies.py --gerar`, com chave de API).

---

## Resultado 1 — qual estratégia recupera melhor

| Estratégia | recall@1 | recall@3 | recall@5 | recall@10 | MRR |
|---|:---:|:---:|:---:|:---:|:---:|
| BM25 (léxico) | 0,07 | 0,20 | 0,23 | 0,25 | 0,130 |
| Embeddings de paráfrase | 0,25 | 0,42 | 0,50 | 0,65 | 0,355 |
| **Embeddings E5** | **0,35** | **0,53** | **0,57** | **0,68** | **0,451** |
| Híbrido (RRF) | 0,15 | 0,33 | 0,42 | 0,60 | 0,272 |

**O BM25 falha porque a pergunta não usa as palavras da lei.** Quem pergunta sobre "devolver uma compra" não escreve "desistir do contrato". Busca léxica não tem como cobrir essa distância, e o resultado de 0,07 de recall@1 mostra o tamanho do problema.

**O híbrido piorou.** Este é o resultado que eu não esperava. A fusão RRF pressupõe que as duas listas tenham qualidade comparável; quando uma é ruim demais, ela injeta candidatos errados nas primeiras posições e derruba a lista boa. Híbrido não é gratuito: só compensa quando o componente léxico tem valor. Aqui não tinha.

---

## Resultado 2 — os prefixos do E5 valem 7 pontos

Modelos da família E5 são treinados para busca **assimétrica** e esperam `query: ` na pergunta e `passage: ` no documento. É uma linha de código que quase todo tutorial omite.

| Configuração | recall@1 | recall@5 | MRR |
|---|:---:|:---:|:---:|
| E5 sem prefixos | 0,28 | 0,53 | 0,400 |
| **E5 com prefixos** | **0,35** | **0,57** | **0,451** |

Antes disso eu tinha usado `paraphrase-multilingual-MiniLM`, que é treinado para similaridade **simétrica** — comparar duas frases do mesmo tipo. Busca não é isso: de um lado uma pergunta curta e coloquial, do outro um artigo longo e formal. Trocar o modelo por um treinado para a tarefa certa rendeu 10 pontos de recall@1.

---

## Resultado 3 — o chunking importa mais que o modelo

| Estratégia de segmentação | Trechos no índice | recall@5 |
|---|:---:|:---:|
| **Por artigo (estrutura da lei)** | 1.093 | **0,57** |
| Janela fixa de 400 caracteres | 1.765 | 0,40 |
| Janela fixa de 800 caracteres | 883 | 0,33 |
| Janela fixa de 1.600 caracteres | 442 | 0,47 |

Segmentar por artigo vale **24 pontos** contra a janela de 800 caracteres. Trocar de modelo rendeu 10.

A razão é jurídica, não técnica: o artigo é a unidade de sentido de uma lei. Uma janela fixa corta o caput dos seus incisos, e um inciso solto muda de significado — "II - noventa dias, tratando-se de fornecimento de serviço" não diz nada sem o caput que o ancora.

Repare que a janela de 1.600 vai melhor que a de 800: pedaços maiores têm mais chance de conter o artigo inteiro por acidente. É o método tropeçando na resposta certa.

**A conclusão que levo para qualquer projeto de RAG: entender a estrutura do documento rende mais que trocar de modelo.**

---

## Resultado 4 — o guard-rail mais comum não funciona

Um RAG que sempre responde é um RAG que inventa. A defesa usual é um limiar de similaridade: abaixo de X, o sistema diz que não sabe. Testei com 10 perguntas que o corpus não responde (imposto de renda, usucapião, registro de marca).

| Limiar | Responde quando deve | Cala quando deve |
|---|:---:|:---:|
| 0,80 | 1,00 | 0,00 |
| 0,84 | 1,00 | 0,40 |
| 0,86 | 0,60 | 0,90 |
| 0,88 | 0,12 | 1,00 |

Mediana da similaridade do topo: **0,864** nas perguntas legítimas, **0,850** nas impossíveis. As distribuições se sobrepõem quase completamente.

Não existe limiar bom. Para calar em 90% das impossíveis, você deixa de responder 40% das legítimas. O E5 comprime as similaridades numa faixa estreita, e a distância entre "achei o artigo certo" e "achei qualquer artigo" some.

**O que sobrou como defesa:** o prompt em `gerar_resposta.py` obriga o modelo a escrever "Os trechos consultados não respondem a essa pergunta" quando o contexto não sustenta a resposta. Julgar o conteúdo é mais confiável que julgar um número de similaridade — mas isso custa uma chamada de LLM, e continua sem métrica até alguém medir.

---

## Como funciona

```
Pergunta ->  embedding (query:)  ->  busca por cosseno  ->  top-k artigos
                                                                 |
                                          contexto + prompt com citação obrigatória
                                                                 |
                                                     LLM  ->  resposta com (LGPD art. 18)
```

## Como executar

```bash
git clone https://github.com/thiagolopes-ai/rag-juridico.git
cd rag-juridico
pip install -r requirements.txt

python preparar_corpus.py            # baixa as leis e segmenta em artigos
python avaliar.py                    # mede a recuperação
python experimentos.py --o-que chunking --tamanhos 800
python experimentos.py --o-que abstencao

# só recuperação, sem chamar modelo nenhum
python gerar_resposta.py --so-recuperar "Tenho quanto tempo para devolver uma compra online?"

# com geração — copie .env.example para .env e preencha a chave
python gerar_resposta.py "Tenho quanto tempo para devolver uma compra online?"
```

A primeira execução baixa o modelo de embedding (cerca de 450 MB) e indexa os 1.020 artigos em torno de 60 segundos em CPU.

---

## Limitações

- **recall@5 de 0,55 não serve para produção.** Em quase metade das perguntas o artigo certo não chega ao modelo. Um reranqueador é o próximo passo óbvio.
- **40 perguntas é pouco.** O intervalo de confiança em cima disso é largo; diferenças de 2 ou 3 pontos entre configurações não são conclusivas.
- **O gabarito é meu.** Escrevi as perguntas e escolhi os artigos. Verifiquei cada um contra o texto da lei, mas não é gabarito independente.
- **Um artigo por pergunta.** Várias perguntas jurídicas se respondem com dois ou três artigos combinados. A métrica atual não captura isso.
- **A geração teve só uma avaliação preliminar** (ver a atualização acima): sem chamadas isoladas e sem revisão jurídica independente.
- **Leis mudam.** O corpus é um retrato do Planalto na data em que foi baixado.

## Próximos passos

- [ ] Reranqueador cross-encoder sobre o top-20 — é onde está o maior ganho disponível
- [ ] Gabarito com múltiplos artigos por pergunta
- [ ] Ampliar para 150 perguntas e reportar intervalo de confiança
- [ ] Reduzir a sensibilidade da busca a quem pergunta (ver teste de viés)
- [ ] Repetir a avaliação da geração com chamadas isoladas de API e revisão humana
- [ ] Testar um modelo de embedding treinado em português jurídico
- [ ] Indexar também os parágrafos e incisos como unidades próprias, ligados ao caput

---

## Licença

MIT — veja [LICENSE](LICENSE). O texto das leis é de domínio público.
# rag-juridico
RAG sobre LGPD, CDC e CLT — recuperação medida com gabarito, comparação de BM25, embeddings e híbrido, e um teste de abstenção que reprovou o guard-rail mais comum
