# New-model intake template

Copy this into a new page under `research-threads/`. Complete source-backed
fields before running experiments. Unknown is not unsupported.

- Status: proposed / blocked / exploratory / promoted / closed
- Model ID, immutable revision, license:
- Config, tokenizer and template revisions:
- Primary sources and date checked:
- Model architecture, layer/operator groups, weight/state shapes:
- Precision and quantization formats, offload and memory requirements:
- Runtime/hardware capability matrix (documented / smoke-tested / measured):
- Authorized environment, resource and publication constraints:
- Platform tracks, owners, isolated resources and branch/run namespaces:
- Reference baseline, deployment baseline, matched controls, effective settings:
- Shared workload revision, metric semantics and cross-platform parity limits:
- Workload and metric definitions:
- Quality/correctness checks and acceptance budget:
- Hypotheses, controls, expected mechanism and priority:
- Evidence needed for promotion, stopping rule:
- Data and reproduction paths (only once they exist):
- Blockers, negative results and limitations:
- Related research threads, experiment IDs and upstream PRs:

Use the [playbook](new-model-optimization-playbook.md) for the procedure,
[EVIDENCE.md](../EVIDENCE.md) for claim grading and
[DATA_POLICY.md](../DATA_POLICY.md) for publication. Do not reserve an experiment
ID for a release alone or report planned cells as measured.
