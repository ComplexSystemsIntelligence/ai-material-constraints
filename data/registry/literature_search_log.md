# Literature search log

Date of all searches: 2026-11-19. Period filter: publication years 2010-2026. Databases: OpenAlex (works API, `title_and_abstract.search` filter, relevance-sorted) and Crossref (works API, `query.bibliographic`, relevance-sorted). Scopus and Web of Science were not available; this is a targeted search, not a systematic review.

## Queries as run

| Database | String | Query as run | Total hits | Records retrieved |
|---|---|---|---|---|
| OpenAlex | Q1 | `("artificial intelligence" OR "AI infrastructure" OR "data center" OR "data centers" OR "data centre" OR "data centres") AND (mineral OR minerals OR material OR materials OR copper OR gallium OR "electrical steel") AND (constraint OR constraints OR bottleneck OR bottlenecks OR "supply chain" OR "material flow")` | 5650 | 1000 |
| OpenAlex | Q2 | `("computing capacity" OR "computational demand" OR "compute demand") AND (mineral OR minerals OR "material availability" OR "material intensity")` | 56 | 56 |
| OpenAlex | Q3 | `("system dynamics" OR "dynamic material flow" OR "partial equilibrium" OR "delay differential" OR "capacity expansion") AND (copper OR "critical mineral" OR "critical minerals" OR "grid equipment")` | 243 | 243 |
| OpenAlex | Q4 | `("data center" OR "data centers" OR "data centre" OR "data centres" OR "AI infrastructure") AND ("endogenous supply" OR "endogenous capacity" OR "demand rationing" OR "feasible growth" OR "resource constraint" OR "resource constraints")` | 254 | 254 |
| OpenAlex | Q1b (narrowed material terms, complete retrieval) | `("artificial intelligence" OR "AI infrastructure" OR "data center" OR "data centers" OR "data centre" OR "data centres") AND (mineral OR minerals OR copper OR gallium OR "electrical steel" OR "critical materials" OR "raw materials" OR "critical metals") AND (constraint OR constraints OR bottleneck OR bottlenecks OR "supply chain" OR "material flow" OR shortage OR scarcity)` | 1096 | 1096 |
| Crossref | Q1 | `artificial intelligence data center mineral demand supply constraint` | 4282630 | 200 |
| Crossref | Q1 | `AI infrastructure critical minerals copper bottleneck supply chain` | 2062663 | 200 |
| Crossref | Q1 | `data centre material flow copper gallium electrical steel` | 4572831 | 200 |
| Crossref | Q2 | `computing capacity mineral material availability` | 1913625 | 200 |
| Crossref | Q2 | `compute demand material intensity minerals` | 801147 | 200 |
| Crossref | Q3 | `system dynamics copper supply demand price model` | 6067322 | 200 |
| Crossref | Q3 | `dynamic material flow copper critical minerals capacity expansion` | 2980636 | 200 |
| Crossref | Q3 | `delay differential metal cycle partial equilibrium copper` | 1529041 | 200 |
| Crossref | Q3 | `grid equipment transformer supply chain capacity expansion constraint` | 1188890 | 200 |
| Crossref | Q4 | `data center endogenous supply resource constraint feasible growth` | 4200048 | 200 |
| Crossref | Q4 | `AI infrastructure demand rationing resource constraints capacity` | 1514025 | 200 |
| OpenAlex citation chasing | amoah2026 | `cites:W7164677346 / referenced_works` | forward 7; backward 46 of 48 | 53 |
| OpenAlex citation chasing | gambaro2025 | `cites:W4408989704 / referenced_works` | forward 5; backward 87 of 91 | 92 |
| OpenAlex citation chasing | yao_dvorkin2026 | `cites:W7155061540 / referenced_works` | forward 1; backward 52 of 53 | 53 |
| OpenAlex citation chasing | yao_gep2026 | `cites:W4417145603 / referenced_works` | forward 3; backward 48 of 48 | 51 |
| OpenAlex citation chasing | ryter2025 | `cites:W4413044593 / referenced_works` | forward 23; backward 49 of 49 | 72 |
| OpenAlex citation chasing | yao_dvorkin_arxiv | `cites:W7155061540 / referenced_works` | forward 1; backward 52 of 53 | 53 |
| OpenAlex citation chasing | yao_gep_arxiv | `cites:W4417145603 / referenced_works` | forward 3; backward 48 of 48 | 51 |

Notes on syntax. OpenAlex has no truncation operator, so `data cent*`, `mineral*`, `constraint*` were expanded into explicit singular/plural and US/UK spellings. Crossref has no Boolean syntax; each string was run as two to four keyword variants and only the 200 most relevant records per variant were kept (Crossref 'total hits' counts any record sharing a word and is not a meaningful hit count).

Cap. OpenAlex string Q1 returned 5650 records; only the 1000 most relevant were retrieved. To limit the effect of the cap, a narrowed variant (Q1b: generic `material(s)` replaced by named material terms, `shortage`/`scarcity` added) was retrieved completely (1096 records).

Citation chasing. Backward (reference lists) and forward (citing works) records were pulled from OpenAlex for the five closest works: Amoah et al. 2026, Gambaro et al. 2025, Yao & Dvorkin 2026 (journal and arXiv records resolve to one OpenAlex work), Yao, Bernstein & Dvorkin 2026 (same), Ryter et al. 2025. Counts are in the table above; a few references were not resolvable in OpenAlex (e.g. 46 of 48 for Amoah).

## Screening counts

| Step | Records |
|---|---|
| Raw records from all queries and citation chasing | 5274 |
| Unique after DOI and title deduplication | 4644 |
| Passed rule-based keyword prefilter on title+abstract | 1777 |
| Title/abstract screened by classifier model (inclusion criteria of the task) | 1335 |
| - of which included | 52 |
| Not classifier-screened (screening capacity exhausted) | 442 |
| - of which passed a title keyword rule and were read manually (titles) | 217 |
| - of which kept after manual title screening | 24 |
| Closest prior works that the screening had not kept | 9 |
| **Works in `literature_coding.csv`** | **85** |
| - flags coded manually from full text or abstract | 42 |
| - flags coded from title or by keyword rule (marked provisional) | 43 |

Prefilter rule (regular expressions on title+abstract): keep if (computing/data-centre term AND material-or-hardware term AND supply/constraint term) OR (named mineral/metal/equipment term AND supply/constraint term AND deployment/infrastructure term) OR (material term AND dynamic-model term AND deployment term).

Inclusion criteria applied: a quantitative model or assessment that (a) links material or equipment supply or demand to data-centre/AI/computing growth, or (b) models material or equipment supply constraints on closely analogous infrastructure growth (grid, energy-transition technologies, electric vehicles), or (c) couples a dynamic metal-cycle model with a technology deployment path. Excluded: AI methods applied to mining or supply chains, data-centre energy/water studies without materials, qualitative commentary, materials science.

## Limitations

1. The classifier screening stopped after 1335 of 1777 prefiltered records because the screening capacity was exhausted. The remaining 442 records (by first source: 292 OpenAlex, 81 Crossref, 69 citation chasing) were handled by a title keyword rule followed by manual reading of 217 titles; 225 records with no material, computing or supply term in the title were dropped without reading the abstract.
2. Half of the matrix rows have provisional flags (title-only or keyword-rule coding). The conclusion below rests on the manually coded rows; no provisional row has both an AI/computing endpoint and a supply-to-capacity feedback.
3. Grey literature and preprints (SSRN, Zenodo, Research Square, ChemRxiv) are included and labelled in the venue column; they are not peer reviewed.
4. Works whose abstracts are missing from OpenAlex/Crossref (most Elsevier records) were screened on titles only.
5. Agency and industry reports (IEA Energy and AI 2025; S&P Global, Copper in the Age of AI 2026) are outside the bibliographic databases and are documented in the parameter registry, not in this table.
