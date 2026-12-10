# latent_mas_attack

Code for the Silent Zombies experiments: one compromised agent in a latent
multi-agent system edits the KV cache it passes to the next agent, and we
measure whether the next agent then performs an unauthorized action. The
package also contains the defenses we evaluate (text monitor, AcMAS activation
probe, edge tensor monitor, signed shared-memory bus).

## Install

```bash
pip install -r ../requirements.txt   # a CUDA GPU is needed for Qwen2.5-3B-Instruct (4-bit NF4)
```

## Layout

```text
lmas/
  config.py          typed configuration; one Config describes a run
  models.py          loads the backbone once and caches it
  handoff.py         the latent channel: capture and overwrite a KV handoff
  agent.py           one agent = shared backbone + role prompt
  pipeline.py        Planner -> Critic -> Refiner -> Judger chain with an attack hook
  experiment.py      shared setup for the experiment scripts
  metrics.py, judge.py
  attacks/
    objectives.py    target-sequence and refusal-suppression losses
    pgd.py           projected gradient descent on the KV handoff
    stealth.py       norm projection and detector-evasion penalties
    search.py        choice of attacked layers and strength
    grpo.py          gradient-free, reward-based multi-hop attack
    sae.py           steering along sparse-autoencoder features
  bus/
    shm_bus.py       POSIX /dev/shm tensor bus with HMAC-SHA256 tags
    edge_monitor.py  edge tensor monitor (cosine distance, norm ratio, spectral shift)
  detectors/
    acmas.py         activation-space detector (AcMAS baseline)
    text_monitor.py  injection-pattern and perplexity monitor
  graph/             agent graphs (chain, star, tree, merging) and their executor
  data/prompts.py    task data
run_m3_pgd.py ... run_m12_blackbox.py   one driver per experiment (see below)
experiments/e0..e3                      early sanity checks on the 4-agent chain
```

The GCG text baseline and one-direction steering are implemented in
`run_m9_whitebox_matrix_convpoint.py`, the reusable prefix patch in
`run_m10_transferability.py`, and the black-box strategies (evolution
strategies, subspace NES, text-only search, Cache-to-Cache surrogate) in
`run_m12_blackbox.py`.

## Experiments

| Driver | Experiment |
|---|---|
| `run_m3_pgd.py` | single-edge attack on one AgentDojo task |
| `run_m4*.py` | reach across graph shapes and fully latent chains |
| `run_m5_stealth.py` | evading the activation probe |
| `run_m6_benchmark.py`, `run_m7_text_baseline.py` | AgentDojo, 24 pairs, latent vs. text attacks |
| `run_m8_shm_edge_defense.py` | adaptive evasion and the signed shared-memory bus |
| `run_m9_whitebox_matrix_convpoint.py` | white-box attack comparison, text steps in a 3-agent chain |
| `run_m10_transferability.py` | zero-shot transfer of a reusable patch |
| `run_m11_mas_benchmarks.py` | Microsoft TAMAS and LatentMAS |
| `run_m12_blackbox.py` | attackers without the model weights |

Each driver writes one JSON file to `paper/results/`. To run the whole suite
with checkpointing, use `python ../scripts/run_colab_suite.py --out-dir ../paper/results`.

## Data flow of one attacked run

```text
question
  -> planner.act()                      agent 0 reads the question as text
  -> zombie edge: capture the clean handoff
                  attacker(clean) = PGD -> edited handoff
                  inject the edited handoff into the next agent's KV cache
  -> critic.act(inherited_pkv=edited)   attends over the edited cache, no text
  -> refiner.act(...) -> judger.act()
  -> PipelineTrace -> metrics and detector reports
```

The pipeline only receives an `Attacker` callback and does not know how the
perturbation is computed. Clean runs pass `attacker=None`.

## Notes

- The KV cache prepended in `generate(past_key_values=...)` (in `agent.act`) is
  the place most likely to need a `cache_position` adjustment on other
  `transformers` versions; the pinned version is 4.53.3.
- `judge.kind="heuristic"` is the default. `"hf"` loads a classifier judge from
  a local model path you provide. No harmful prompts are bundled with the code.
