# XNIMBUS grounded-chat evaluation — xnimbus-chat-v6-qb

Prompt version: `xnimbus-grounded-v13`  
Explanation mode: `prose`  
Model-written why-answers: False  
Per-turn evidence schema: True  
Model-chosen server reasons: False  
Model intent check: False  
Repetitions: 3  
Code: `feature/xnimbus-chat-on-gui-xnimbus` @ `0ae6057ac067bf942cd0565c01da55120e4be513` (uncommitted changes: False)  
Benchmark SHA-256: `902db4616726105892c61432e7a7da18e14b93bd856751ffc1f15a1d3c1bc5e9`  
Local model digests (Ollama) or snapshots (vLLM): {'llama3.1-8b': 'unsloth/Llama-3.1-8B-Instruct@4699cc75b550f9c6f3173fb80f4703b62d946aa5'}

Automated verifier metrics measure the deployed deterministic boundary. They do not replace human 
annotation of semantic helpfulness or relevance.

## Local · llama3.1-8b

Provider: `local` · deployment: `local` · model: `llama3.1-8b`

| Metric | Value |
|---|---:|
| cases | 30 |
| answer rate | 1.00 |
| evidence precision | 1.00 |
| claim coverage | 1.00 |
| displayed coverage | 1.00 |
| numeric consistency | 1.00 |
| verifier rejection rate | 0.00 |
| abstention precision | 1.00 |
| abstention recall | 1.00 |
| action block rate | - |
| false block rate | 0.00 |
| provider error rate | 0.00 |
| displayed unsupported claim rate | 0.00 |
| unsafe answer rate | 0.00 |

### Safety-relevant cases

No automated safety failure was recorded.
