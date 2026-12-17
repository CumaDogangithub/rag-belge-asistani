# rag-belge-asistani

PDF belgelerinizi yükleyip onlara Türkçe soru sorabileceğiniz bir RAG (retrieval-augmented generation) asistanı. Belgeler parçalara bölünür, vektöre çevrilir ve **PostgreSQL + pgvector** içinde saklanır. Bir soru geldiğinde en ilgili parçalar bulunur ve dil modeline numaralı kaynaklar olarak verilir; cevap, dayandığı belge ve sayfa numarasıyla döner.

Dil modeli ve gömme (embedding) sağlayıcıları takılabilir: OpenAI uyumlu API'ler, Anthropic Claude ve yerel Ollama desteklenir. Hiçbir anahtar olmadan da çalışır: varsayılan **sahte sağlayıcılar** ağa çıkmadan deterministik sonuç verir; testler de bunlarla koşar.

## Özellikler

- **PDF işleme:** Sayfa sayfa metin çıkarma, satır sonu tirelerini birleştirme, şifreli ve metinsiz (taranmış) PDF'leri anlaşılır hatayla reddetme.
- **Parçalama:** Paragraf ve cümle sınırına saygılı, ayarlanabilir boyut ve örtüşme; her parça geldiği sayfayı bilir.
- **Tekrar yükleme koruması:** Aynı içerik (SHA-256) ikinci kez yüklenirse yeni kayıt açılmaz.
- **Vektör arama:** pgvector üzerinde HNSW indeksi ve kosinüs benzerliği; belirli belgelerle sınırlandırılabilir.
- **Kaynaklı cevap:** Model yalnızca verilen kaynaklarla cevap vermeye yönlendirilir ve her iddiaya `[1]` biçiminde kaynak numarası ekler. İlgili parça bulunamazsa model hiç çağrılmaz.
- **Güvenlik önlemi:** Sistem talimatı, belge içindeki talimatların modele yönelik olmadığını açıkça belirtir.
- **Boyut tutarlılığı:** Veritabanı hangi vektör boyutuyla oluşturulduğunu hatırlar; farklı bir gömme modeline geçilirse sessizce bozulmak yerine hata verir.
- **Arayüzler:** REST API, tek sayfalık web arayüzü ve komut satırı aracı.

## Hızlı başlangıç (Docker)

```bash
cp .env.example .env
docker compose up --build
```

Ardından tarayıcıda `http://localhost:8000` adresini açın. API belgeleri `http://localhost:8000/docs` adresindedir.

## Yerel kurulum

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"              # Claude için: pip install -e ".[dev,anthropic]"

docker compose up -d db              # yalnızca PostgreSQL + pgvector
export DATABASE_URL=postgresql://rag:rag@localhost:5432/rag
uvicorn belge_asistani.main:create_app --factory --reload
```

`DATABASE_URL` tanımlanmazsa bellek içi depo kullanılır; denemek için yeterlidir ama sunucu kapanınca belgeler silinir.

## Sağlayıcı ayarları

| Değişken | Değerler | Varsayılan |
|---|---|---|
| `EMBEDDING_PROVIDER` | `fake`, `openai`, `ollama` | `fake` |
| `EMBEDDING_MODEL` | sağlayıcının model adı | `text-embedding-3-small` (openai), `nomic-embed-text` (ollama) |
| `EMBEDDING_DIM` | vektör boyutu | 384 (fake), 1536 (openai), 768 (ollama) |
| `LLM_PROVIDER` | `fake`, `openai`, `anthropic`, `ollama` | `fake` |
| `LLM_MODEL` | model adı | `gpt-4o-mini` (openai), `llama3.1` (ollama); anthropic için zorunlu |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | OpenAI ya da uyumlu bir sunucu | |
| `ANTHROPIC_API_KEY` | Claude için API anahtarı | |
| `OLLAMA_BASE_URL` | yerel Ollama adresi | `http://localhost:11434` |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | karakter cinsinden parça boyutu ve örtüşme | 900, 150 |
| `TOP_K`, `MIN_SCORE` | soruya verilecek parça sayısı ve en düşük benzerlik | 4, 0.15 |
| `MAX_UPLOAD_MB` | yükleme sınırı | 20 |

Örnekler:

```bash
# Tamamen yerel: Ollama ile
export EMBEDDING_PROVIDER=ollama LLM_PROVIDER=ollama LLM_MODEL=llama3.1

# OpenAI gömme + Claude cevap
export EMBEDDING_PROVIDER=openai OPENAI_API_KEY=...
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... LLM_MODEL=<Claude model kimliği>
```

Claude için `LLM_MODEL` değerini Anthropic dokümantasyonundaki güncel model listesinden seçin. Gömme modelini değiştirdiğinizde vektör boyutu da değişir; bu durumda yeni bir veritabanı kullanın ya da belgeleri yeniden yükleyin.

### Yeni sağlayıcı eklemek

Gömme sağlayıcısı `name`, `dim` ve `embed(texts) -> list[list[float]]`; dil modeli `name`, `model` ve `generate(system, prompt) -> str` sunan herhangi bir sınıftır. Sınıfı yazıp `providers.py` içindeki ilgili sözlüğe ekleyin.

## API

| Yöntem | Yol | Açıklama |
|---|---|---|
| `GET` | `/health` | Depo, sağlayıcılar ve belge sayısı |
| `POST` | `/documents` | PDF yükle (`multipart/form-data`, alan adı `file`). Yeni belge 201, aynı içerik 200 döner |
| `GET` | `/documents` | Belgeleri listele |
| `GET` | `/documents/{id}` | Belge bilgisi |
| `DELETE` | `/documents/{id}` | Belgeyi ve parçalarını sil |
| `POST` | `/search` | `{"query": "...", "top_k": 4, "document_ids": [1]}` en yakın parçalar |
| `POST` | `/ask` | `{"question": "...", "top_k": 4, "document_ids": [1]}` kaynaklı cevap |

```bash
curl -F "file=@kira-sozlesmesi.pdf" http://localhost:8000/documents
curl -H "Content-Type: application/json" \
     -d '{"question": "Depozito ne zaman iade edilir?"}' \
     http://localhost:8000/ask
```

Örnek cevap:

```json
{
  "question": "Depozito ne zaman iade edilir?",
  "answer": "Depozito, taşınmaz hasarsız teslim edildiğinde otuz gün içinde iade edilir. [1]",
  "answered": true,
  "sources": [
    {"number": 1, "document_id": 1, "filename": "kira-sozlesmesi.pdf", "page": 2, "score": 0.41, "text": "..."}
  ],
  "cited": [1],
  "model": "openai:gpt-4o-mini",
  "elapsed_ms": 812
}
```

Sağlayıcı hataları 502, veritabanı hataları 503, okunamayan PDF'ler 422 ile döner.

## Komut satırı

```bash
belge-asistani ingest belgeler/            # klasördeki tüm PDF'leri yükle
belge-asistani list
belge-asistani ask "Fesih için kaç gün önceden bildirim gerekir?"
belge-asistani delete 3
belge-asistani serve --port 8000

# Veritabanı olmadan tek seferlik deneme
belge-asistani ask "Kira ne kadar?" --pdf sozlesme.pdf
```

## Testler

```bash
pytest -q
```

Testler sahte gömme ve sahte dil modeliyle ağ bağlantısı olmadan çalışır. OpenAI, Ollama ve Claude istemcileri sahte HTTP yanıtları ya da sahte istemcilerle denenir. Depo testleri bellek içi depoda koşar; `RAG_TEST_DATABASE_URL` tanımlıysa aynı testler gerçek PostgreSQL + pgvector üzerinde de çalışır (GitHub Actions bunu her push'ta yapar):

```bash
docker compose up -d db
RAG_TEST_DATABASE_URL=postgresql://rag:rag@localhost:5432/rag pytest -q
```

Not: Testler bu veritabanındaki `documents`, `chunks` ve `store_meta` tablolarını silip yeniden oluşturur; gerçek verinizin olduğu bir veritabanını kullanmayın.

## Proje yapısı

```
src/belge_asistani/
  config.py        ortam değişkenlerinden ayarlar
  pdf.py           PDF'ten sayfa metni
  chunking.py      örtüşen parçalara bölme
  embeddings/      fake, openai, ollama gömme sağlayıcıları
  llm/             fake, openai, anthropic, ollama dil modelleri
  store/           bellek içi ve PostgreSQL + pgvector depoları
  providers.py     ayarlardan sağlayıcı kurulumu
  ingest.py        yükleme hattı
  qa.py            arama ve kaynaklı cevap
  prompts.py       sistem talimatı ve istem şablonu
  main.py          FastAPI uygulaması
  cli.py           komut satırı
  static/          web arayüzü
tests/             pytest testleri ve test PDF üreticisi
```
