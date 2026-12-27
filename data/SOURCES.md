# Knowledge-base sources

The chatbot's knowledge base was built from **41 Arabic web documents**
across **eight categories** about ancient Egyptian daily life, religion,
agriculture, industries, science and medicine, art and architecture,
government and military, and general history. The documents were split
into **428 unique chunks** (2,500 characters, 500 overlap; ~157k words
across the unique chunks) and embedded with
`intfloat/multilingual-e5-base` into ChromaDB (collection
`egypt_knowledge`).

The machine-readable version of this list is
[`sources.json`](sources.json), used by
[`scripts/build_vectordb.py`](../scripts/build_vectordb.py).

## Attribution and licensing — please read

- **The scraped text is not included in this repository and must not
  be redistributed.** Only the source URLs are documented here, for
  attribution and reproducibility.
- Arabic Wikipedia content is available under
  [CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/); reuse
  requires attribution and share-alike.
- The other sites are commercial/editorial websites whose terms are
  not verified here. If you rebuild the corpus, respect each site's
  terms of use and `robots.txt`, scrape politely (the build script
  waits 2 seconds between requests), and keep the resulting text for
  your own local/research use unless you have permission to share it.
- Answers produced by the chatbot are grounded in these sources;
  chunk metadata (`source`, `category`, `filename`) preserves the
  origin URL so answers can be traced back and attributed.

## Sources by category

### daily_life (7 documents)

- https://ar.wikipedia.org/wiki/المرأة_في_مصر_القديمة
- https://ar.wikipedia.org/wiki/مصر_القديمة
- https://arabicpost.net/ثقافة/2024/07/11/المصريين-القدماء-2/
- https://hurghadalovers.com/ar/the-ancient-egyptian-family/
- https://jazeeljo.com/ancegycivi/
- https://mawdoo3.com/الحياة_الاجتماعية_في_مصر_القديمة
- https://mused.com/ru/stories/272/kyf-knt-lhy-lywmy-fy-msr-lqdym-bljyz/

### religion (6 documents)

- https://ar.wikipedia.org/wiki/آلهة_مصر_القديمة
- https://ar.wikipedia.org/wiki/ديانة_قدماء_المصريين
- https://ar.wikipedia.org/wiki/كتاب_الموتى
- https://mawdoo3.com/أهمية_الديانة_المصرية_القديمة_ومصادرها_وخصائصها
- https://mused.com/ar/stories/359/ldyn-lmsry-lqdym-bmbd-lqsr/
- https://www.marefa.org/الدين_في_مصر_القديمة

### agriculture (5 documents)

- https://ar.wikipedia.org/wiki/الزراعة_في_مصر_القديمة
- https://hurghadalovers.com/ar/agriculture-in-ancient-egypt/
- https://planting.mawdoo3.com/p/أدوات-الزراعة-في-مصر-القديمة
- https://planting.mawdoo3.com/p/معلومات-عن-الزراعة-في-مصر-القديمة
- https://www.marefa.org/الزراعة_في_مصر_القديمة

### industries (4 documents)

- https://ar.wikipedia.org/wiki/الصناعة_في_مصر_القديمة
- https://hurghadalovers.com/ar/industry-in-ancient-egypt/
- https://www.independentarabia.com/node/221546/
- https://www.skynewsarabia.com/varieties/1416968-%D8%B5%D9%86%D8%B9-%D8%A7%D9%84%D9%85%D8%B5%D8%B1%D9%8A%D9%88%D9%86-%D8%A7%D9%84%D9%82%D8%AF%D9%85%D8%A7%D8%A1-%D8%A7%D9%84%D8%AC%D8%B9%D8%A9%D8%9F-%D9%88%D9%84%D9%85%D8%A7%D8%B0%D8%A7-%D8%A7%D8%B4%D8%AA%D9%87%D8%B1%D8%AA%D8%9F

### science_and_medicine (6 documents)

- https://ar.wikipedia.org/wiki/إمحوتب
- https://ar.wikipedia.org/wiki/الرياضيات_في_مصر_القديمة
- https://ar.wikipedia.org/wiki/الطب_في_مصر_القديمة
- https://ar.wikipedia.org/wiki/بردية_إيبرس
- https://ar.wikipedia.org/wiki/علم_الفلك_المصري
- https://www.marefa.org/الطب_المصري_القديم

### art_and_architecture (6 documents)

- https://ar.wikipedia.org/wiki/أبو_الهول
- https://ar.wikipedia.org/wiki/الأهرامات_المصرية
- https://ar.wikipedia.org/wiki/العمارة_في_مصر_القديمة
- https://ar.wikipedia.org/wiki/الفن_في_مصر_القديمة
- https://ar.wikipedia.org/wiki/وادي_الملوك
- https://www.marefa.org/العمارة_المصرية_القديمة

### government_and_military (3 documents)

- https://ar.wikipedia.org/wiki/فرعون
- https://ar.wikipedia.org/wiki/ماعت
- https://ar.wikipedia.org/wiki/وزير_(مصر_القديمة)

### general (4 documents)

- https://ar.wikipedia.org/wiki/أدب_مصري_قديم
- https://ar.wikipedia.org/wiki/تاريخ_مصر_القديمة
- https://ar.wikipedia.org/wiki/حجر_رشيد
- https://www.tboacademy.com/ar/blog/exploring-ancient-culture-of-egypt

## Final corpus composition

| Category | Documents |
| --- | --- |
| daily_life | 7 |
| religion | 6 |
| agriculture | 5 |
| industries | 4 |
| science_and_medicine | 6 |
| art_and_architecture | 6 |
| government_and_military | 3 |
| general | 4 |
| **Total** | **41** |

Source domains: `ar.wikipedia.org` (23), `www.marefa.org` (4), `hurghadalovers.com` (3), `mawdoo3.com` (2), `mused.com` (2), `planting.mawdoo3.com` (2), `arabicpost.net` (1), `jazeeljo.com` (1), `www.independentarabia.com` (1), `www.skynewsarabia.com` (1), `www.tboacademy.com` (1).

## Rebuilding

```bash
# Scrape the URLs above and build the vector store locally
python scripts/build_vectordb.py --from-urls --output vectordb

# Or build from a local all_documents.json you already have
# (list of {category, url, filename, content} objects)
python scripts/build_vectordb.py --from-json path/to/all_documents.json --output vectordb

# List what would be scraped, without any network access
python scripts/build_vectordb.py --dry-run
```

The build script deduplicates identical chunks before embedding, and
now uses 1,000-character chunks (150 overlap) by default, so a rebuilt
store has more, smaller chunks than the original 428. Pages also change
over time, so a rebuild may not reproduce the exact original corpus.
