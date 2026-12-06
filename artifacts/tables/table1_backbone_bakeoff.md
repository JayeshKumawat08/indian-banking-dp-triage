| Encoder | CosMean | CosStd | Macro-F1 | FIN_RISK Rec | Hinglish F1 | Devanagari F1 | Selection Status |
|---|---|---|---|---|---|---|---|
| Indic-SBERT-NLI | 0.279 | 0.163 | 0.615 | 0.708 | **0.562** | 0.487 | Selected |
| Multilingual-E5-Base | 0.797 | 0.037 | **0.624** | **0.723** | 0.504 | **0.521** | Not selected |
| MPNet-Multilingual-v2 | 0.252 | 0.173 | 0.598 | 0.646 | 0.489 | 0.520 | Not selected |
| Vanilla MuRIL | 0.993 | 0.003 | -- | -- | -- | -- | Rejected (collapsed narrow-cone anisotropy) |

*Note:* Vanilla google/muril-base-cased raw mean-pooled embeddings: L2 norm 0.6284 ± 0.0035; cosine statistics on 1k-pair samples.
