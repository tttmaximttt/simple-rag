# RAG Studio

A self-hosted RAG (retrieval-augmented generation) server you can run with one command. A web UI walks you through setup, then you upload PDFs and ask questions about them. An admin page shows health and diagnostics.

## Quick start

```bash
git clone https://github.com/tttmaximttt/simple-rag && cd simple-rag
docker compose up -d --build
```

Open http://localhost:8080 and log in. On first start the app creates the user `admin` with a **temporary password** and prints it to the logs:

```bash
docker compose logs app | grep -A1 "first-run login"
#   RAG Studio first-run login:  user admin  temporary password 3kQ9...
```

After that first login you must choose your own password (10 or more characters) before anything else is available. Then the **Setup** page opens.

1. **Vector database.** The default is PostgreSQL + pgvector, which is bundled. Its connection string is pre-filled (`postgresql://rag:rag@postgres:5432/rag`). You can also pick Qdrant (`docker compose --profile qdrant up -d`, URL `http://qdrant:6333`) or embedded Chroma, which needs no server.
2. **Embeddings.** Choose Local (runs on CPU in the container, no key needed, downloads the model on first use), any OpenAI-compatible API, or Ollama.
3. **LLM.** Choose Anthropic Claude, any OpenAI-compatible API, or Ollama.
4. **Retrieval.** Set the chunk size and overlap in tokens, and top-K. Chunks are capped at the embedding model's input limit, and the wizard shows the limit.

For embeddings and the LLM, the **Model** field lists the models the provider offers, fetched with the key and URL you entered. Pick **Other…** to type a name the list doesn't show. If the list can't be fetched, the field becomes a text box and shows the provider's error. Saved keys are shown masked and reused only with the URL they were saved for: change a URL and you have to enter the key again. Rotating a key or moving to a proxy URL doesn't require a re-index.

Saving a change that the stored vectors depend on (vector database, collection, embedding provider or model) while documents are indexed asks whether to re-index them. A different embedding model always needs a new collection, since vectors from two models can't be mixed, and Setup suggests a name.

### Tokenization

Text is chunked by tokens, not characters. Each page is split into sentences, and whole sentences are packed into chunks up to the size limit. A sentence that is longer than the limit is split on token boundaries. The last sentences of each chunk are carried into the next one as overlap. Chunks never cross pages, so each citation points to one page.

Token counts come from tiktoken `cl100k_base`, which is baked into the image. These counts are exact for OpenAI embedding models. Most open models (bge, nomic, and others) use their own tokenizers, which produce more tokens for the same text, so for those models the chunk size is capped at 75% of the model's limit. If tiktoken can't load, the app falls back to an approximate count. The Admin page shows which tokenizer is active.

Press **Test** on each step, then **Save**. Then go to **Documents** to add PDFs. Once a file shows `ready`, use **Chat**.

While a document is indexed, the Documents page shows its progress (pages read, then chunks embedded), and queued documents show their place in the queue. **Cancel** stops a queued or running document and removes its vectors, so it isn't searchable until you **Re-index** it. Large PDFs are read by up to 4 processes in parallel. Before chunking, lines repeated on most pages (running headers and footers), private-use font glyphs and letter-spaced text ("C h e c k  t h e") are cleaned up. Search returns distinct pages: up to 3 matching chunks from the same page are merged into one source. `top_k` is at most 50.

**Questions in another language than the documents.** Each document's language is detected when it's indexed. With **Rewrite questions into search queries** on (Setup → Retrieval, off by default), every search (Chat, `/v1/query`, `/v1/retrieve`, MCP `search` and `ask`) first asks the LLM to turn the question into a few search queries in the documents' languages, using the terms a spec sheet would use. An English "engine volume" question then finds "Cilindrada cm3 2.360" in a Spanish catalog. Results of all queries are combined by rank, the question's own best pages are kept, and the answer is written in the question's language. This costs one extra LLM call per search. `/v1/retrieve` and MCP `search` take `"rewrite": true` or `false` to turn it on or off for one request, and return the extra queries they searched with in `queries`, as does the Admin retrieval debugger. MCP `list_documents` shows each document's language.

### Adding many PDFs at once

- **Files or folders:** drag many files or whole folders onto the Documents page, or use **Choose files** or **Choose folder**. Subfolders are included, and anything that isn't a PDF is ignored. Each file gets its own progress bar and result.
- **A list of URLs:** under **More ways to add documents**, paste PDF links, one per line. You can also call `POST /v1/documents/urls` with `{"urls": [...]}`.
- **A server folder:** copy PDFs into `./import` next to `docker-compose.yml` (mounted read-only at `/import`), then click **Import from server folder**. You can run it again any time, and only new files are added.
- **The API:** send several `-F files=@...` fields in one `POST /v1/documents` request.

Duplicates are detected by content hash and skipped. So are files that aren't real PDFs and files over `MAX_UPLOAD_MB`. Each one is reported with the reason. A single request accepts a limited number of files (the UI sends one file per request, so folders of any size work), and a request whose body exceeds `MAX_REQUEST_MB` is rejected with 413 as soon as that is known.

Limits:

- An upload request takes at most 100 files (more returns 400). The UI sends one file per request, so folders of any size work.
- An upload request's whole body is capped at `MAX_REQUEST_MB` (1024 by default). A larger `Content-Length` gets 413 before the body is read, and a chunked body gets 413 as soon as it passes the cap.
- URL import takes at most 100 URLs per request, and each download stops after 120 s in total, redirects, connecting and headers included.
- URL import refuses private, loopback, link-local and reserved addresses on every redirect hop, unless `ALLOW_PRIVATE_URLS=1`. Skipped URLs get a generic reason such as `download failed`, `took too long`, `HTTP 404` or `invalid URL`. A blocked address, a host that doesn't resolve and a refused connection all read `download failed`, so the reason doesn't reveal which internal names exist; the event log has the details.
- Questions and search queries are capped at 4000 characters.
- The queries log keeps the newest 5000 rows.
- Every response carries `Content-Security-Policy`, `X-Frame-Options`, `X-Content-Type-Options: nosniff` and `Referrer-Policy` headers.

### Fully local, with no API keys

```bash
docker compose --profile ollama up -d --build
docker compose exec ollama ollama pull llama3.1
docker compose exec ollama ollama pull nomic-embed-text
```

Then pick Ollama for both embeddings and the LLM (URL `http://ollama:11434`).

## How retrieval works

```mermaid
flowchart LR
  subgraph Ingest
    direction LR
    A[PDF] --> B[Clean headers, footers<br/>and glyphs]
    B --> C[Sentences packed into<br/>token chunks per page]
    C --> D[Embeddings +<br/>keyword index]
    D --> E[(Vector store)]
  end
  subgraph Query
    direction LR
    Q[Question] --> R[Optional rewrite into<br/>the documents' languages]
    R --> S[Vector search +<br/>keyword search]
    S --> F[RRF fusion]
    F --> X[Optional cross-encoder<br/>rerank of the top N chunks]
    X --> M[Merge up to 3<br/>chunks per page]
    M --> N[Answer with<br/>page citations]
  end
  E -.-> S
```

- **Clean:** [`app/pdftext.py`](app/pdftext.py) extracts each page's text, drops lines repeated on many pages (running headers and footers), private-use font glyphs and letter-spacing, and detects each document's language.
- **Chunk:** [`app/tokenizer.py`](app/tokenizer.py) packs whole sentences into token-sized chunks with overlap, one page at a time.
- **Embed:** [`app/providers/embeddings.py`](app/providers/embeddings.py) runs local fastembed, an OpenAI-compatible API or Ollama.
- **Store and keyword index:** [`app/stores/`](app/stores/) holds [pgvector](app/stores/pgvector_store.py) (with Postgres full-text search), [Qdrant](app/stores/qdrant_store.py) and [Chroma](app/stores/chroma_store.py) (both with the in-memory BM25 index in [`bm25.py`](app/stores/bm25.py)), behind the interface in [`__init__.py`](app/stores/__init__.py).
- **Rewrite, search, fuse and merge:** [`app/rag.py`](app/rag.py) (`rewrite`, `retrieve`, `fuse`) runs every query by vector and keyword, fuses the rankings by reciprocal rank and merges a page's chunks into one source.
- **Rerank:** [`app/providers/reranker.py`](app/providers/reranker.py) runs a local fastembed cross-encoder (CPU or CUDA) or a Cohere-style `/rerank` API.
- **Answer:** `rag.answer` in [`app/rag.py`](app/rag.py) writes the answer with `[n]` page citations for the Chat page, `/v1/query` and MCP `ask`. `/v1/retrieve` and MCP `search` ([`app/mcp_server.py`](app/mcp_server.py)) return the retrieved pages without an answer.

## Results

| config | Recall@1 | Recall@5 | MRR@10 | Recall@1 exact | Recall@1 cross-language | p95 latency |
|---|---|---|---|---|---|---|
| vector | 51.5% [39.4–63.6] | 87.9% [78.8–95.5] | 0.692 [0.609–0.774] | 44.4% [25.9–63.0] | 47.4% [26.3–68.4] | 13 ms |
| vector-rewrite | 51.5% [39.4–63.6] | 87.9% [78.8–95.5] | 0.691 [0.608–0.774] | 44.4% [25.9–63.0] | 47.4% [26.3–68.4] | 2558 ms |
| hybrid | 62.1% [50.0–74.2] | 93.9% [87.9–98.5] | 0.763 [0.687–0.838] | 59.3% [40.7–77.8] | 52.6% [31.6–73.7] | 13 ms |
| hybrid-rewrite | 62.1% [50.0–74.2] | 95.5% [89.4–100.0] | 0.763 [0.686–0.838] | 59.3% [40.7–77.8] | 52.6% [31.6–73.7] | 2684 ms |
| hybrid-rerank | 84.8% [75.8–92.4] | 100.0% [100.0–100.0] | 0.920 [0.871–0.962] | 88.9% [77.8–100.0] | 84.2% [68.4–100.0] | 4652 ms |
| hybrid-rerank-gpu | 84.8% [75.8–92.4] | 100.0% [100.0–100.0] | 0.918 [0.869–0.962] | 88.9% [77.8–100.0] | 84.2% [68.4–100.0] | 426 ms |

2026-11-05 · commit `fdd7c03` · Windows-11, Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, 32 cores, NVIDIA GeForce RTX 4080 · embeddings `local:BAAI/bge-small-en-v1.5` · reranker `local:BAAI/bge-reranker-v2-m3-int8 top 30` (hybrid-rerank); `local:BAAI/bge-reranker-v2-m3 top 30` (hybrid-rerank-gpu) · 66 questions over 4 PDFs · 95% bootstrap intervals in brackets

Generated by `python -m evals.report` from [`evals/results/`](evals/results/).

Hybrid search lifts Recall@1 from 51.5% to 62.1% and MRR@10 from 0.692 to 0.763. The biggest gain is on the exact slice (codes, numbers and names), from 44.4% to 59.3%, with p95 latency unchanged at 13 ms. Reranking the top 30 fused chunks with the cross-encoder raises Recall@1 to 84.8% and MRR@10 to 0.920 (0.918 with the fp32 model). That costs 4652 ms at p95 on the CPU (int8 model) and 426 ms on the GPU (fp32 model). Once hybrid is on, the query rewrite doesn't move Recall@1, overall (62.1%) or on the cross-language slice (52.6%), and only lifts Recall@5 from 93.9% to 95.5%. Without hybrid it changes neither. In return it raises p95 latency to 2558 ms (vector) and 2684 ms (hybrid), the cost of one call to a hosted LLM per query.

Paired over the same questions, matched by id (`python -m evals.compare`), reranking's Recall@1 gain over hybrid is clear: it wins 17 questions and loses 2 (p < 0.001, exact sign test p < 0.001). Hybrid's Recall@1 gain over vector, 10 wins and 3 losses, is not significant at the 5% level (p 0.063, sign test p 0.092), though its MRR gain is (p 0.009, sign test p 0.004). None of the rewrite's changes, overall or on the cross-language slice, is significant (every p ≥ 0.22). These p-values are not corrected for the number of comparisons.

How the questions were labeled and what each metric means: [evals/README.md](evals/README.md).

## What's different from a basic RAG demo

- **Retrieval quality is measured, not claimed.** 66 labeled questions over 4 PDFs, with Recall@1/5/10, MRR and latency per config ([`evals/`](evals/)). `test_dataset_labels_match_the_pdfs` in [`tests/test_evals.py`](tests/test_evals.py) checks every label against the PDFs' extracted page text, so a label can't point at the wrong page.
- **Cross-language retrieval.** An English question is rewritten by the LLM into search queries in each document's language (`rag.rewrite`), so it can match a Spanish document. Its effect is measured. On this set it doesn't change Recall@1, overall or on the cross-language slice (47.4% for vector and 52.6% for hybrid, with or without it). With hybrid it lifts overall Recall@5 from 93.9% to 95.5%.
- **Keyword search in every store, behind one interface.** pgvector uses Postgres full-text search with a text-search configuration per document language. Qdrant and Chroma use an in-memory BM25 index built from the stored chunks and kept current on upsert and delete ([`app/stores/`](app/stores/)).
- **The reranker scores chunks, not merged pages,** so the cross-encoder's input is never a merged page that has to be cut off (`rag._rerank`).
- **Page-exact citations.** Chunks never cross a page break, so every source is exactly one page ([`app/tokenizer.py`](app/tokenizer.py)).
- **The same retrieval behind an MCP server and an HTTP API** with read and write API keys ([`app/mcp_server.py`](app/mcp_server.py), `/v1` in [`app/main.py`](app/main.py)).

## Design decisions and trade-offs

- **Chunks never cross pages.** Why: every citation points at exactly one page. Cost: a sentence or table that runs over a page break is split, and neither half carries the other's context.
- **Token chunking with tiktoken, and a 75% cap for other tokenizers.** Why: a model's input limit is in tokens, and characters per token vary by language and content, so a character-based chunk can exceed it and be cut off without warning. Cost: `cl100k_base` is exact only for OpenAI models. Open models (bge, nomic) use tokenizers that count more tokens for the same text, so for every provider except OpenAI-compatible APIs the chunk size is capped at 75% of the model's limit, which leaves some of the input window unused.
- **Reciprocal rank fusion instead of blending scores.** Why: cosine similarity and BM25 scores are on different scales that shift with the query and the collection, so a weighted sum needs tuning that doesn't carry over. RRF uses only each list's ranks. Cost: it throws away how far apart the scores were, so a strong single match counts no more than its rank.
- **Reranking chunks rather than pages.** Why: a cross-encoder reads a few hundred tokens, and a page of up to 3 merged chunks would be cut off. Cost: it scores more, shorter passages (the top N chunks), so a page whose answer is spread over two chunks is judged one chunk at a time.
- **Hybrid search on and the rewrite off by default.** Why: on the eval set hybrid lifts Recall@1 from 51.5% to 62.1% (MRR@10 0.692 to 0.763) at the same 13 ms p95, while the rewrite leaves Recall@1 at 62.1% and the cross-language slice at 52.6%, and only lifts Recall@5 from 93.9% to 95.5%, for 2684 ms p95 and an LLM call on every search. Cost: a question in another language than the documents relies on the embedding model alone, so turn the rewrite on in Setup → Retrieval for a multilingual collection with an English-only embedding model. These defaults apply to new installs: saved settings keep their values. The reranker stays off, since its 4652 ms p95 on the CPU depends on the hardware.
- **Three stores behind one interface.** Why: users can pick a bundled pgvector, a Qdrant server or embedded Chroma, and switch without changing anything else. Cost: keyword search is implemented twice, Postgres full-text search for pgvector and the BM25 index for the other two, and both have to behave the same way. The evals here ran on Chroma only, so these numbers don't cover pgvector's keyword ranking.
- **The faithfulness judge is the same model that answers** (`evals/run.py --answers`). Why: it's cheap and needs no second provider, and the same judge across runs makes runs comparable. Cost: the score is only relative. A model is likely to accept its own claims, so it isn't an absolute measure of faithfulness.

## Limitations

- Only PDFs with a text layer are supported. Scanned PDFs need OCR, which is not built in yet.
- One ingestion worker processes files one at a time.
- If you change the embedding model, you need to re-index. Use a new collection name if the vector dimension changes.
- The eval set is small (66 questions over 4 PDFs) and was labeled by the author, with no second reviewer.
- With reranking, Recall@5 reaches 100.0% on this set, so Recall@1 and MRR are the columns that separate configs.
- The eval PDFs are rebuilt from source text, without the originals' layouts, tables or scans, so they test retrieval more than PDF parsing.
- Latency was measured on one machine, the one in the line under the Results table.

## Admin login and security

- The whole web UI and every internal `/api` route sit behind the admin login: setup, documents, chat, the admin page, and API keys. Without a session you only see the login form.
- **First run:** the app creates the user `admin` with a temporary password, either random and printed to the logs or taken from `ADMIN_PASSWORD`. The first login forces a password change, and until then every other route returns 403.
- Passwords are stored as scrypt hashes. A session is an HttpOnly, SameSite=Strict cookie that lasts 7 days. It is also Secure when the request came over HTTPS or `PUBLIC_URL` starts with `https://`. Changing the password signs out all other sessions.
- After 5 failed logins from one IP, that IP is locked out for 5 minutes. Logins, failed logins, logouts, and password changes go into the event log on the Admin page.
- **Forgot the password?** Run `docker compose exec -u app app python -m app.auth reset-admin` (as the `app` user, so the files it writes in `/data` stay readable by the server). It prints a new temporary password, which must again be changed at login.
- `/v1` and `/mcp` don't use the login. They use API keys, which you create on the Admin page.
- **Key scopes.** A key is `read` (the default) or `write`. Read keys can search, ask, list and fetch. Uploading, importing, deleting, re-indexing and cancelling documents need a write key. Tick **allow uploads (write)** when creating a key under Admin → API keys, or send `{"name": "...", "scope": "write"}` to `POST /api/admin/keys`. Keys made on the Connect page are always read keys. Give write keys only to the apps that upload.
- **URL imports** refuse private, loopback and LAN addresses by default, so the server can't be used to reach internal services. Set `ALLOW_PRIVATE_URLS=1` to allow them, for example to import from a file server on your network.
- The container runs as the unprivileged user `app`. See [Upgrading](#upgrading-an-existing-install) for volumes created by older versions.

## Running on a server

```bash
PORT=8080 PUBLIC_URL=https://rag.example.com docker compose up -d --build
```

Put a TLS reverse proxy (Caddy, nginx, Traefik) in front of it, so that the login cookie and API keys only travel over HTTPS. When you do:

- The app only trusts `X-Forwarded-For` and `X-Forwarded-Proto` from the addresses in `FORWARDED_ALLOW_IPS`, so the per-IP login lockout sees real client IPs. With docker compose it defaults to the docker range `172.16.0.0/12`: a proxy on the host (or a tunnel such as `cloudflared`) reaches the app from the docker network gateway, and the port is only published on `127.0.0.1`, so only host processes and this project's containers can connect from there. If docker gave the network another range (`docker network inspect`), or you publish the port on other interfaces, set it to the proxy's address instead. Never set it to `*`, or anyone can fake their IP.
- Make the proxy overwrite `X-Forwarded-For` with the real client address. Otherwise a client can send its own header, fake its IP and get around the lockout. Caddy does this by default. In nginx, add:
  ```nginx
  proxy_set_header X-Forwarded-For $remote_addr;
  proxy_set_header X-Forwarded-Proto $scheme;
  proxy_set_header Host $host;
  ```
- Forward the original `Host` header (nginx: `proxy_set_header Host $host;`) or set `PUBLIC_URL`. Otherwise the cross-origin check rejects every change made from the web UI with 403.
- Set `PUBLIC_URL` to the `https://` address so the login cookie is marked Secure even if the proxy doesn't send `X-Forwarded-Proto`.

API keys for model providers are stored in `/data/config.json` on the `rag-data` volume with mode 600, and the UI never shows them back.

## Using it from your apps (HTTP API)

Once PDFs are ingested, any app or script can query the RAG at `http://<host>:8080/v1`. Create an API key under **Admin → API keys** and send it as `Authorization: Bearer <key>` (or as an `X-API-Key` header). The `/v1` endpoints always require a key.

**Ask a question** and get an answer with sources:

```bash
curl -s http://localhost:8080/v1/query \
  -H "Authorization: Bearer $RAG_KEY" -H "Content-Type: application/json" \
  -d '{"question": "What does the contract say about termination?", "top_k": 5}'
```

```json
{
  "answer": "The contract can be terminated with 30 days notice [1] ...",
  "sources": [{"filename": "contract.pdf", "page": 4, "score": 0.83, "text": "...", "doc_id": "...", "chunk": 12}],
  "timing_ms": {"retrieve": 42, "generate": 1310}
}
```

**Retrieval only**, if you want to use the chunks with your own LLM or agent:

```bash
curl -s http://localhost:8080/v1/retrieve -H "Authorization: Bearer $RAG_KEY" \
  -H "Content-Type: application/json" -d '{"query": "termination clause", "top_k": 8}'
```

**Upload PDFs** (needs a **write** key; read keys get 403) and **list documents**:

```bash
curl -s http://localhost:8080/v1/documents -H "Authorization: Bearer $RAG_KEY" -F files=@report.pdf -F files=@manual.pdf
curl -s http://localhost:8080/v1/documents -H "Authorization: Bearer $RAG_KEY"
```

The OpenAPI spec of the `/v1` API is at `/v1/openapi.json`. The **Connect** page in the UI shows these addresses for your server and ready-to-paste setups for each client below, filled with a key you create there.

## Connecting Claude and ChatGPT

RAG Studio exposes an **MCP server** at `/mcp` (streamable HTTP) with four tools:

- `search(query, top_k)` returns matching passages, each with an id.
- `fetch(id)` returns the full text of one page.
- `ask(question)` returns an answer generated by the LLM configured here, with sources.
- `list_documents()` lists the uploaded documents.

The `search` and `fetch` names and result shapes follow the convention that ChatGPT connectors and deep research expect.

The **Connect** page in the UI shows the MCP URL for your server and the setup for each client below. Authentication uses an API key from **Connect** or **Admin → API keys**. Send it as `Authorization: Bearer <key>`. Clients that only take a URL can append `?key=<key>` instead. The key then shows up in the URLs of proxy logs, so use a dedicated key that you can revoke.

> Hosted clients (claude.ai, ChatGPT, the Claude API, and the OpenAI API) connect from the provider's cloud. They need a **public HTTPS URL**, for example `https://rag.example.com`. On a laptop, use a tunnel such as `cloudflared tunnel --url http://localhost:8080` or ngrok. Claude Code and the `mcp-remote` bridge for Claude Desktop also work with `localhost`.

### Claude Code

```bash
claude mcp add --transport http simple-rag http://localhost:8080/mcp \
  --header "Authorization: Bearer $RAG_KEY"
```

### Claude Desktop

**Option 1:** open Settings → Connectors → Add custom connector, and enter `https://rag.example.com/mcp?key=<key>`.

**Option 2:** for a local server, add this to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "simple-rag": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "http://localhost:8080/mcp", "--header", "Authorization: Bearer ${RAG_KEY}"],
      "env": { "RAG_KEY": "rag_..." }
    }
  }
}
```

### claude.ai (web and mobile)

Open Settings → Connectors → Add custom connector, and enter `https://rag.example.com/mcp?key=<key>`. Then turn the connector on in a chat from the tools menu.

### Claude API (MCP connector)

```bash
curl https://api.anthropic.com/v1/messages \
  -H "x-api-key: $ANTHROPIC_API_KEY" -H "anthropic-version: 2023-06-01" \
  -H "anthropic-beta: mcp-client-2025-11-20" -H "content-type: application/json" \
  -d '{
    "model": "claude-opus-5-5", "max_tokens": 4096,
    "mcp_servers": [{"type": "url", "url": "https://rag.example.com/mcp", "name": "simple-rag",
                     "authorization_token": "'"$RAG_KEY"'"}],
    "tools": [{"type": "mcp_toolset", "mcp_server_name": "simple-rag"}],
    "messages": [{"role": "user", "content": "Search my documents for the termination clause and summarize it."}]
  }'
```

### ChatGPT: custom GPT with Actions

1. Open Explore GPTs → Create → Configure → Create new action.
2. Choose **Import from URL** and enter `https://rag.example.com/v1/openapi.json`. That spec covers only the `/v1` API and includes the server URL. Set `PUBLIC_URL` so the URL in the spec is your HTTPS address.
3. Under **Authentication**, choose API Key with auth type **Bearer**, and paste a RAG Studio key.
4. In the instructions, write something like: "Use searchDocuments or askDocuments to answer questions from my documents, and cite the filename and page."

### ChatGPT: connector (MCP)

In ChatGPT, turn on developer mode under Settings → Connectors → Advanced. Then create a connector with the URL `https://rag.example.com/mcp?key=<key>` and no authentication.

### OpenAI API (Responses API, remote MCP)

```bash
curl https://api.openai.com/v1/responses \
  -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-5",
    "tools": [{"type": "mcp", "server_label": "simple-rag", "server_url": "https://rag.example.com/mcp",
               "headers": {"Authorization": "Bearer '"$RAG_KEY"'"}, "require_approval": "never"}],
    "input": "Search my documents for the termination clause and summarize it."
  }'
```

From any other app or agent framework, you can call the plain HTTP API above (`/v1/retrieve` and `/v1/query`) directly.

### Changing the PostgreSQL password

The bundled database is only reachable inside the compose network, but change its default password anyway for anything beyond local use. Set `POSTGRES_PASSWORD` before the **first** `docker compose up` (for example in `.env`), then use the same password in the connection string on the Setup page (`postgresql://rag:<password>@postgres:5432/rag`). The variable only takes effect when the `pg-data` volume is created. On an existing install, also run `docker compose exec postgres psql -U rag -c "ALTER USER rag PASSWORD '<password>'"`, then update the DSN in Setup.

### Upgrading an existing install

The container no longer runs as root. Its entrypoint starts as root only to `chown` the `/data` volume to the `app` user when it isn't already owned by it, then drops privileges, so volumes created by older versions are fixed automatically on the first start. If your platform forbids starting as root, run once `docker compose run --rm -u root --entrypoint chown app -R app:app /data` and set `user: app` in the compose file.

Image tags are pinned (`pgvector/pgvector:0.8.0-pg16`, `ollama/ollama:0.5.7`). Bump them deliberately; a pgvector major PostgreSQL change needs a dump and restore.

## Admin & diagnostics

The **Admin** page shows:

- Health and latency for the vector store, embeddings, and LLM (the LLM check is on demand because each check is one API call).
- Document counts by status, the ingestion queue, the vector count, and disk space.
- Query stats for the last 24 hours: count, average latency, and errors. A log of recent queries splits each one into retrieval and generation time.
- A **retrieval debugger** that runs a query against the vector store and shows the chunks and scores, without calling the LLM.
- An event log of ingestion results, errors, and config changes.
- API keys: create them (read or write), revoke them, and see each key's scope and when it was last used.
- **Re-index all**, for after you change the chunking or the embedding model.

## Configuration

| Env var | Default | Meaning |
|---|---|---|
| `PORT` | `8080` | Host port |
| `ADMIN_USER` | `admin` | Username of the first-run admin account |
| `ADMIN_PASSWORD` | empty | Temporary first-run password (random and printed to the logs when empty). Must be changed at first login |
| `PUBLIC_URL` | empty | Public HTTPS base URL, used as the server in `/v1/openapi.json` |
| `MAX_UPLOAD_MB` | `100` | Max size per PDF (uploads and URL imports) |
| `MAX_REQUEST_MB` | `1024` | Max body of one upload request, all files together. Larger requests get 413. Keep it at least `MAX_UPLOAD_MB`, or single large PDFs are refused |
| `ALLOW_PRIVATE_URLS` | empty | Set to `1` to let URL import fetch private, loopback and LAN addresses (blocked by default) |
| `POSTGRES_PASSWORD` | `rag` | Password of the bundled PostgreSQL. Change it, see below |
| `IMPORT_DIR` | `/import` | Folder scanned by "Import from server folder" |
| `DATA_DIR` | `/data` | Config, uploads, metadata DB, embedded Chroma |

## Layout

```
app/main.py          FastAPI routes (setup, documents, chat, admin)
app/mcp_server.py    MCP server (/mcp) for Claude, ChatGPT, and other MCP clients
app/rag.py           PDF parsing, chunking, ingestion worker, answering
app/auth.py          Admin login, sessions, password reset CLI
app/config.py        Settings persisted from the wizard
app/db.py            SQLite metadata: documents, queries, events
app/providers/       Embedding and LLM clients
app/stores/          pgvector, Qdrant, and Chroma backends
app/static/          Web UI (no build step)
```

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
DATA_DIR=./data uvicorn app.main:app --reload --port 8080
```

### Continuous integration

`.github/workflows/ci.yml` runs on every pull request and every push to `main`: the unit tests (`python -m pytest -q`) and the end-to-end tests in local mode (`e2e/run.sh --local`, Chroma and the fake models) on Python 3.12, plus a `pip-audit` of the pinned dependencies. The audit lists known vulnerabilities in the job summary but doesn't fail the build, because some have no fixed release yet. Dependabot (`.github/dependabot.yml`) opens weekly pull requests for Python dependencies and monthly ones for GitHub Actions and the Docker base image.

### End-to-end tests

`e2e/` drives a real running stack from the outside: the first-run login and setup wizard, uploads, chat and the Admin page in a browser (Playwright), plus the `/v1` API and the MCP server over HTTP. By default the models are a small fake OpenAI-compatible server (`e2e/fake_models.py`), so no API keys are needed and answers are deterministic.

```bash
e2e/run.sh            # fresh docker stack (app + pgvector + fake models) on port 18080, removed afterwards
e2e/run.sh --local    # no docker: uvicorn + embedded Chroma + fake models (needs python3.12)
e2e/run.sh --keep     # leave the stack running to poke at it; the admin password is e2e-admin-password-1
e2e/run.sh -k mcp -x  # other arguments go to pytest
```

The script uses the active virtualenv or `./.venv`, installs `e2e/requirements.txt`, and downloads Playwright's Chromium on first run. The docker stack runs as its own compose project (`rag-e2e`), so it doesn't touch your real data or containers.

To test with real models, pick them with env vars (the tests then check the same facts against real answers):

```bash
E2E_EMBEDDINGS=openai E2E_LLM=anthropic OPENAI_API_KEY=sk-... ANTHROPIC_API_KEY=sk-ant-... e2e/run.sh
E2E_EMBEDDINGS=local E2E_LLM=openai OPENAI_API_KEY=sk-... e2e/run.sh   # fastembed, downloads the model
E2E_VECTOR_STORE=qdrant e2e/run.sh                                      # or chroma; default pgvector
```

Other settings (`E2E_PORT`, `E2E_BUILD=0` to reuse the built image, `E2E_INGEST_TIMEOUT`, `E2E_CHROMIUM` for an existing Chromium binary) are described in `e2e/run.sh` and `e2e/conftest.py`.
