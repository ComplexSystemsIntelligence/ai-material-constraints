# Source registry

| File | Content |
|---|---|
| `parameter_registry.csv` | one row per source value: definition, value, range, unit, reference year, geography, source key, page or table, status, access date and how the source was read |
| `sources.bib` | bibliography; the keys match `source_key` |
| `literature_search_log.md` | databases, queries, record counts, inclusion criteria and limitations of the literature search |
| `literature_coding.csv` | 85 works coded for five model features |

The parameters the model actually reads are in `../model/model_parameters.csv`; its column `registry_id` points to this registry.
