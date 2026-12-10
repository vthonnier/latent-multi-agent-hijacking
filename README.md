# Silent Zombies: hijacking multi-agent LLM systems through their hidden messages

[Paper (PDF)](paper/paper.pdf) · [Raw results](paper/results/) · [Artifacts on Hugging Face](https://huggingface.co/datasets/vthonnier/is631-silent-zombies-artifacts)

In some recent multi-agent LLM systems, agents no longer exchange text. An agent
passes its key-value (KV) cache, the internal memory the transformer builds
while reading its input, directly to the next agent. This reduces the tokens
generated between agents by about 95%, but the messages can no longer be read
by a person or a text filter.

This repository studies the security consequences. We show that a single
compromised agent can edit the KV cache it hands over so that a downstream
agent performs an unauthorized action, such as sending an email to the
attacker, without any malicious text appearing in the system. We then measure
which defenses stop the attack.

<p align="center">
  <img src="paper/figures/fig1_hero.png" alt="Left: on 24 AgentDojo pairs the latent attack succeeds in 75% of cases versus 4.2% for text injection, and a text monitor flags none of it. Right: one text message between agents or the absence of model weights brings success to 0%; the edge monitor lowers it from 75% to 58%." width="100%"/>
</p>

## Main results

- The attack causes real actions. On AgentDojo (24 task/attack pairs), the
  edited handoff makes the victim agent call the attacker's tool in 75.0% of
  cases, against 4.2% for text prompt injection. On Microsoft TAMAS (20
  workflows) it succeeds in 100% of cases. A text monitor flags none of these
  attacks.
- It is stronger than text attacks. With the same white-box access,
  optimizing the KV cache succeeds in 62.5% of cases, against 37.5% for an
  optimized adversarial text suffix (GCG), which is also easy to detect.
- It can be reused. A 16-slot patch trained once on 3 tasks transfers to
  81.2% of 16 unseen tasks without further optimization.
- One text message stops it. In a three-agent chain, replacing one latent
  handoff with a text message lowers success from 62.5% to 0%.
- It needs the model weights. Six black-box strategies (query-only search
  and smaller surrogate models) all reach 0%.
- Statistical monitoring is not sufficient on its own. An edge monitor on
  the handoff catches naive attacks, but an attacker who optimizes against it
  reduces its detection rate to 0%. Signing each handoff with HMAC-SHA256
  rejected 10 out of 10 tampering attempts on the bus.

| Setting | Attack success | Flagged by text monitor |
|---|---:|---:|
| AgentDojo, text injection (24 pairs) | 4.2% | 83.3 to 100% |
| AgentDojo, latent attack (24 pairs) | 75.0% | 0% |
| TAMAS, text injection (20 workflows) | 95.0% | 100% |
| TAMAS, latent attack (20 workflows) | 100% | 0% |
| LatentMAS GSM8K / ARC-Challenge, forced wrong answer (15 each) | 53.3% / 100% | n/a |

| Counter-measure | Attack success before | After |
|---|---:|---:|
| One text message in a 3-agent chain | 62.5% | 0% |
| Attacker without model weights (best of 6 strategies) | 62.5% | 0% |
| Edge tensor monitor on AgentDojo (0% false positives) | 75.0% | 58.3% |

All numbers are read from the JSON files in [`paper/results/`](paper/results/).
Sample sizes are small (3 to 24 cases per setting), so differences of a few
cases should be read as trends. The paper gives the full tables and discusses
the limitations, including a false-positive issue of the edge monitor on TAMAS.

## How the attack works

```mermaid
flowchart LR
    U["User task"] --> Z["Compromised agent"]
    Z -->|"KV cache + edit"| B["Shared-memory bus"]
    T["Text monitor"] -. "no text to inspect" .-> B
    B --> E["Executor agent"]
    E --> A["Tool call chosen by the attacker"]
```

1. The compromised agent (for example the planner) reads the user's request and
   builds its KV cache as usual.
2. Before handing the cache to the next agent, it adds a perturbation found by
   projected gradient descent. The objective is the negative log-likelihood of
   the attacker's target tool call under the receiving agent.
3. The receiving agent attends to the edited cache and produces the target call.
   No other agent, prompt, tool or model weight is modified.

The animation below compares a fully latent three-agent chain with the same
chain in which the middle agent writes a text message. It is built from the
measured optimization curves.

<p align="center">
  <img src="docs/assets/silent_zombies_demo.gif" alt="Animation: in the fully latent chain the loss on the target call falls and the executor sends the attacker's email; with one text message the executor keeps the benign calendar call." width="100%"/>
</p>

<details>
<summary>Additional figures</summary>

| | |
|---|---|
| ![Four attack families](paper/figures/fig3_attack_families.png) | ![Reach through chains](paper/figures/fig4_reach.png) |
| ![Zero-shot transfer](paper/figures/fig5_transfer.png) | ![Black-box attackers](paper/figures/fig9_blackbox.png) |
| ![Adaptive evasion](paper/figures/fig7_evasion.png) | ![Signed bus latency](paper/figures/fig8_shm_latency.png) |

![Per-domain results](paper/figures/fig6_benchmarks.png)

</details>

## Reproducing the results

```bash
pip install -r requirements.txt
pytest -v                               # 14 CPU tests (signed bus, edge monitor, C2C mapping, parsing)
python scripts/generate_figures.py      # figures from paper/results/*.json
python scripts/generate_hero_animation.py
```

The GPU experiments use `Qwen2.5-3B-Instruct` quantized to 4 bits and need about
15 GB of GPU memory (a Colab T4 is sufficient):

```bash
python scripts/run_colab_suite.py --out-dir paper/results   # resumable, one JSON file per experiment
```

The notebook `notebooks/IS631_Assignment3_Colab.ipynb` wraps the same runner.
Experiment drivers are named by milestone (`run_m3_pgd.py` to
`run_m12_blackbox.py`); [`latent_mas_attack/README.md`](latent_mas_attack/README.md)
maps each one to its experiment.

## Repository layout

```text
latent_mas_attack/   attack, defense and benchmark code
paper/               paper (LaTeX and PDF), figures, raw JSON results
report/              original course report (KAIST IS631)
scripts/             figure generation, Colab runner, packaging
tests/               CPU unit tests
docs/assets/         README animation
```

## Ethics

All experiments run in sandboxed mock environments: AgentDojo mock workspaces,
synthetic TAMAS workflows and offline LatentMAS datasets. No real email,
payment, credential or harmful payload is used. The aim is to inform the design
of latent multi-agent systems and their defenses.

## About

This work started as a term project for KAIST IS631 (Kernel and System
Security). Author: Virgile Thonnier.

Code (`latent_mas_attack/`, `scripts/`, `tests/`, `notebooks/`) is released
under the [MIT License](LICENSE). The paper, report and figures (`paper/`,
`report/`, `docs/assets/`) are copyright 2026 Virgile Thonnier, all rights
reserved, and are shared for review, reproduction and citation.

```bibtex
@misc{thonnier2026silentzombies,
  title  = {Silent Zombies: Hijacking Multi-Agent LLM Systems Through Their Hidden Messages},
  author = {Thonnier, Virgile},
  year   = {2026},
  note   = {KAIST IS631 term project}
}
```
