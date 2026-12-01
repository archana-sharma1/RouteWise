# Literature review (starting point)

- RouteLLM (Ong et al., ICLR 2025), https://arxiv.org/abs/2406.18665 — uses preference-based routing between stronger and weaker models. Motivates learned routing and cost-sensitive selection; this repository instead predicts three model outcomes using sparse features.
- FrugalGPT (Chen et al., 2023), https://arxiv.org/abs/2305.05176 — explores economical LLM use, including cascades. Cascades can use a first response to decide escalation, unlike the pre-inference routing implemented here.
- RouterBench (2024), https://arxiv.org/abs/2403.12031 — benchmark for multi-model routing using precomputed outcomes. Such data permit counterfactual comparison without rerunning every model for every router.
- LLMRouterBench (2026), https://arxiv.org/abs/2601.07206 — unified routing evaluation framework; a candidate external benchmark for future validation.

## Multi-agent perspective
A central dispatcher can allocate requests among specialist agents based on task, expected performance and resource constraints. Independent endpoint selection is simpler than cooperative multi-agent workflows, which also require coordination, communication costs and failure handling. Evaluate these separately rather than conflating them. Future work: compare single dispatch to sequential escalation and parallel specialist collaboration, accounting for all calls and router overhead.

This is a focused introductory review, not a systematic literature survey. Search and screen additional peer-reviewed work, record inclusion criteria and extract comparable metrics before submission.
