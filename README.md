# 🎮 py-rag-judge

Pipeline de **Corrective RAG (Retrieval-Augmented Generation)** e **LLM-as-a-Judge** desenvolvido em **Python** e **Docker**, aplicado à análise, consulta de especificações e auditoria automatizada de reviews de jogos digitais.

---

## 🎯 Objetivo de Aprendizagem

Este projeto foi criado com foco prático na construção, orquestração e avaliação de arquiteturas modernas de IA Generativa aplicadas a dados reais, cobrindo:

* **RAG Híbrido (Corrective RAG):** Combinar uma base vetorial local (**ChromaDB**) com fallback automático para fontes externas confiáveis (**Steam Store API** e **Wikipedia API**) quando uma informação não existe no banco local, enriquecendo a base dinamicamente.
* **Embeddings & Busca Semântica:** Uso de chamadas de API (`gemini-embedding-001`) via `EmbeddingFunction` customizada no ChromaDB para indexação e recuperação contextual de descrições técnicas e avaliações de jogadores.
* **LLM-as-a-Judge (Avaliação Automatizada):** Implementação de um modelo auditor independente com saídas estruturadas (**Pydantic v2**) para avaliar a qualidade das respostas geradas com base em três métricas objetivas:
  1. **Fidelidade (Faithfulness):** Combate a alucinações, garantindo que a resposta utilize exclusivamente os fatos recuperados.
  2. **Relevância (Relevance):** Verifica se a dúvida do jogador foi respondida de forma clara e útil.
  3. **Precisão de Sentimento (Sentiment Accuracy):** Audita se a classificação (`POSITIVO`, `MISTO` ou `NEGATIVO`) condiz com os reviews recuperados.
* **Resiliência e Infraestrutura:** Orquestração multi-container com **Docker Compose** e tratamento de falhas transitórias da API utilizando *exponential backoff* e *model fallback* (**Tenacity**).

---

## 🏗️ Arquitetura e Fluxo de Execução

```text
[Pergunta do Jogador]
         │
         ▼
┌────────────────────┐      Suficiente? (Sim)     ┌──────────────────────┐
│  ChromaDB (Local)  │ ──────────────────────────► │  Gerador RAG (LLM)   │
└────────────────────┘                             └──────────────────────┘
         │                                                    │
         │ Insuficiente / Jogo novo (Não)                     │ Resposta + Contexto
         ▼                                                    ▼
┌────────────────────┐                             ┌──────────────────────┐
│   Web Fallback     │ ──► Salva no ChromaDB       │   LLM-as-a-Judge     │
│ (Steam / Wikipedia)│                             │  (Auditoria & Notas) │
└────────────────────┘                             └──────────────────────┘
```

### Stack Tecnológica
* **Linguagem:** Python 3.12
* **LLM & Embeddings:** Google GenAI SDK (`gemini-3.7-flash`, `gemini-3.5-flash-lite`, `gemini-embedding-001`)
* **Banco Vetorial:** ChromaDB (serviço isolado em container com volume persistente)
* **Validação de Schema:** Pydantic v2
* **Integrações Externas:** Steam Store API & Wikipedia REST API (`httpx`)
* **Infraestrutura & Testes:** Docker, Docker Compose, Pytest, Tenacity

---

## 📁 Estrutura do Projeto

```text
py-rag-judge/
├── .env                  # Variáveis de ambiente locais (ignorado no Git)
├── .env.example          # Modelo de configuração de ambiente
├── .gitignore            # Arquivos ignorados pelo Git
├── docker-compose.yml    # Orquestração da aplicação Python + ChromaDB
├── Dockerfile            # Build da imagem Python
├── requirements.txt      # Dependências do projeto
├── README.md             # Documentação do projeto
├── src/
│   ├── __init__.py
│   ├── config.py         # Clientes GenAI/Chroma, Embeddings customizados e Retry/Fallback
│   ├── web_fetcher.py    # Integração com Steam Store API e Wikipedia API
│   ├── rag_pipeline.py   # Ingestão, busca vetorial, roteamento Corrective RAG e geração
│   └── evaluate.py       # Menu interativo CLI e auditoria LLM-as-a-Judge
└── tests/
    └── test_judge.py     # Testes unitários automatizados (Pytest)
```

---

## ⚙️ Configuração do Ambiente

### 1. Pré-requisitos
* **Docker** e **Docker Compose** instalados.
* Uma chave de API gratuita gerada no [Google AI Studio](https://aistudio.google.com/apikey).

### 2. Clonar e Configurar Variáveis
Clone o repositório e crie o arquivo `.env` a partir do template:

```bash
git clone [https://github.com/guifs/py-rag-judge.git](https://github.com/guifs/py-rag-judge.git)
cd py-rag-judge
cp .env.example .env
```

Edite o arquivo `.env` e preencha sua `GEMINI_API_KEY`:

```env
GEMINI_API_KEY=sua_chave_aqui
GEMINI_RAG_MODEL=gemini-3.7-flash
GEMINI_JUDGE_MODEL=gemini-3.7-flash
GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
CHROMA_HOST=chromadb
CHROMA_PORT=8000
ANONYMIZED_TELEMETRY=False
```

---

## 🚀 Como Executar

### 1. Construir a Imagem e Iniciar o Menu Interativo
Como o menu utiliza entrada interativa via terminal (`TTY`), utilize `docker compose run --rm app`:

```bash
docker compose build
docker compose run --rm app
```

### 2. Funcionalidades Disponíveis no Menu CLI
Ao iniciar, você terá acesso às seguintes opções:
* **`1. Perguntar sobre um jogo`:** Consulta a base vetorial local (pré-carregada com *Stardew Valley*, *Hollow Knight* e *Don't Starve Together*). Caso o jogo não exista localmente, aciona automaticamente a busca na **Steam Store** / **Wikipedia**, indexa os dados no ChromaDB e audita a resposta com o Juiz.
* **`2. Adicionar Descrição ou Review manualmente`:** Permite cadastrar novas descrições técnicas ou análises de jogadores diretamente no banco vetorial.
* **`3. Listar Descrições e Reviews na base`:** Exibe todos os registros persistidos no ChromaDB, seus metadados e fontes de origem.
* **`4. Rodar bateria de testes padrão`:** Executa cenários de teste cobrindo recuperação factual local, análise de sentimento e fallback na web.

### 3. Comandos Úteis de Operação

* **Executar apenas a bateria de testes em modo batch (sem abrir o menu):**
  ```bash
  docker compose run --rm app python -m src.evaluate --batch
  ```

* **Executar testes unitários com Pytest:**
  ```bash
  docker compose run --rm -v $(pwd)/tests:/app/tests app pytest -v
  ```

* **Parar os containers mantendo os dados salvos no ChromaDB:**
  ```bash
  docker compose down
  ```

* **Resetar completamente o banco vetorial (apagar volume persistente):**
  ```bash
  docker compose down -v
  ```

---

## 📈 Evolução & Histórico de Aprendizado

* **Etapa 1 — Pipeline Base:** Estruturação inicial com Python, ChromaDB em memória e validação estruturada via Pydantic.
* **Etapa 2 — Containerização:** Separação da aplicação Python e do banco vetorial em serviços Docker Compose com persistência de volume e hot-reload.
* **Etapa 3 — Domínio de Jogos & Resiliência:** Adaptação do domínio para análise de reviews de jogos, centralização de modelos via `.env` e implementação de *retry* com *model fallback*.
* **Etapa 4 — Embeddings via API & Corrective RAG:** Substituição do embedding local ONNX pelo `gemini-embedding-001` e integração com as APIs públicas da Steam Store e Wikipedia para enriquecimento dinâmico da base.

---

## 📌 Próximos Passos (Roadmap)

* [ ] **Correção e Expansão da Suíte de Testes (`tests/`):** Atualizar os mocks do `pytest` para refletir a nova assinatura do pipeline com `GeminiEmbeddingFunction`, o roteador de decisão (`QueryRoutingDecision`) e o `web_fetcher`.
* [ ] **Otimização de Latência:** Reduzir o tempo de resposta eliminando chamadas sequenciais redundantes entre roteamento e geração, além de implementar chamadas assíncronas (`client.aio`).
* [ ] **Refinamento na Estruturação dos Dados:** Separar metadados e *chunks* de forma mais granular no ChromaDB (fichas técnicas com gênero, preço, plataformas e mecânicas isoladas das opiniões subjetivas de reviews) para aumentar a precisão do *retrieval*.
