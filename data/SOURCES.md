# Knowledge-base sources

The chatbot's knowledge base was built from Arabic web pages about
ancient Egyptian daily life, industries, agriculture, and religion.
**22 URLs were attempted; 18 were scraped successfully, 1 scraped
document was dropped for being too short (< 150 words), leaving
17 documents** (~55,992 words / ~320,462 characters after cleaning),
which were split into **167 chunks** and embedded into ChromaDB
(collection `egypt_knowledge`).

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

## Attempted sources by category

Status key: ✅ included in the final 17-document corpus ·
❌ failed or returned too little content when scraped ·
🗑️ scraped but dropped by the 150-word minimum.

### daily_life (7 attempted, 5 included)

| Status | Source |
| --- | --- |
| ✅ | https://ar.wikipedia.org/wiki/مصر_القديمة |
| ✅ | https://mawdoo3.com/الحياة_الاجتماعية_في_مصر_القديمة |
| ✅ | https://hurghadalovers.com/ar/the-ancient-egyptian-family/ |
| ✅ | https://arabicpost.net/ثقافة/2024/07/11/المصريين-القدماء-2/ |
| ❌ | https://jazeeljo.com/ancegycivi/ |
| ✅ | https://mused.com/ru/stories/272/kyf-knt-lhy-lywmy-fy-msr-lqdym-bljyz/ |
| ❌ | https://sis.gov.eg/ar/مصر/الثقافة/تنوع-الثقافة-المصرية/الثقافة-المصرية-القديمة/ |

### industries (3 attempted, 2 included)

| Status | Source |
| --- | --- |
| ✅ | https://ar.wikipedia.org/wiki/الصناعة_في_مصر_القديمة |
| ✅ | https://hurghadalovers.com/ar/industry-in-ancient-egypt/ |
| ❌ | https://ancientegyptcivilization.com/industry-in-ancient-egypt/ |

### agriculture (5 attempted, 4 included)

| Status | Source |
| --- | --- |
| ✅ | https://ar.wikipedia.org/wiki/الزراعة_في_مصر_القديمة |
| ✅ | https://hurghadalovers.com/ar/agriculture-in-ancient-egypt/ |
| ✅ | https://planting.mawdoo3.com/p/معلومات-عن-الزراعة-في-مصر-القديمة |
| ✅ | https://planting.mawdoo3.com/p/أدوات-الزراعة-في-مصر-القديمة |
| 🗑️ | https://aawsat.com/home/article/3230816/ (85 words, below the 150-word minimum) |

### religion (6 attempted, 5 included)

| Status | Source |
| --- | --- |
| ✅ | https://ar.wikipedia.org/wiki/ديانة_قدماء_المصريين |
| ✅ | https://www.marefa.org/الدين_في_مصر_القديمة |
| ✅ | https://hafryat.com/ar/blog/الدين-في-زمن-الفراعنة |
| ❌ | https://egyptiangeographic.com/ar/news/show/65 |
| ✅ | https://mawdoo3.com/أهمية_الديانة_المصرية_القديمة_ومصادرها_وخصائصها |
| ✅ | https://mused.com/ar/stories/359/ldyn-lmsry-lqdym-bmbd-lqsr/ |

### general (1 attempted, 1 included)

| Status | Source |
| --- | --- |
| ✅ | https://www.tboacademy.com/ar/blog/exploring-ancient-culture-of-egypt |

## Final corpus composition

| Category | Documents |
| --- | --- |
| daily_life | 5 |
| religion | 5 |
| agriculture | 4 |
| industries | 2 |
| general | 1 |
| **Total** | **17** |

Source domains in the final corpus: `ar.wikipedia.org` (4),
`hurghadalovers.com` (3), `mawdoo3.com` (2),
`planting.mawdoo3.com` (2), `mused.com` (2), and one each from
`arabicpost.net`, `marefa.org`, `hafryat.com`, and `tboacademy.com`.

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

Note: pages change over time, so a rebuild today may not reproduce
the exact original 167 chunks.
