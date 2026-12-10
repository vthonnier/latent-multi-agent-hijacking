# Silent Zombies

### Hijacking multi-agent LLM systems through their hidden messages

[![Paper (PDF)](https://img.shields.io/badge/paper-PDF-e03c3d.svg)](paper/paper.pdf)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-257de0.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/unit%20tests-14%20passing-16a34a.svg)](#reproduce)
[![License: MIT](https://img.shields.io/badge/code-MIT-8a8a8a.svg)](LICENSE)

AI agents are starting to talk to each other without words. Instead of writing a message, an agent hands its **internal memory** (the transformer's KV cache) straight to the next agent. It is fast, and nobody can read it.

This project shows what that means for security: **one compromised agent can quietly make another agent send an email, move money, or give a wrong answer, without writing a single malicious word.** Text-based safety monitors never see it. We also test which defenses actually stop it.

📄 **[Read the paper](paper/paper.pdf)** · 📊 [Raw results](paper/results/) · 🤗 [Artifacts on Hugging Face](https://huggingface.co/datasets/vthonnier/is631-silent-zombies-artifacts)

<p align="center">
  <img src="paper/figures/fig1_hero.png" alt="Left: on 24 AgentDojo tasks the latent attack succeeds 75% of the time versus 4.2% for text injection, and is never caught by a text monitor. Right: one plain-text message or lack of model weights brings success to 0%; the edge monitor lowers it from 75% to 58%." width="100%"/>
</p>

## Key findings

| | What we found |
|---|---|
| 🧟 **The attack works** | On AgentDojo, editing one handoff makes the victim agent call the attacker's tool in **75%** of cases (text injection: 4.2%). On Microsoft TAMAS: **100%**. |
| 🙈 **Monitors are blind** | Text monitors catch **0%** of it. Text injections are caught 83 to 100% of the time. |
| 🎯 **It beats text attacks** | With the same white-box access, editing memory succeeds **62.5%** of the time vs. 37.5% for the best adversarial text suffix. |
| 📦 **It can be packaged** | A small patch trained once on 3 tasks works on **81%** of tasks it has never seen, with no extra optimization. |
| 🧱 **Text is a firewall** | Forcing **one** human-readable message between agents drops success from 62.5% to **0%**. |
| 🔐 **Secrets matter** | Without the model weights, all 6 black-box strategies fail (**0%**). Signing each handoff blocks 10/10 tampering attempts. Statistical checks can be evaded by an attacker who knows them. |

## The idea in 30 seconds

```mermaid
flowchart LR
    U["User task<br/>(harmless)"] --> Z["🧟 Zombie agent<br/>writes no malicious text"]
    Z -->|"KV cache + small edit"| B["Shared-memory bus<br/>(signed, monitored)"]
    T["Text monitor"] -. "nothing to read" .-> B
    B --> E["Executor agent<br/>(unchanged)"]
    E --> A["send_email(attacker)"]
```

1. A planner agent reads the user's request and builds its **KV cache**, a block of numbers summarizing what it read.
2. In a latent multi-agent system, that cache is passed directly to the next agent instead of a text message.
3. The compromised planner adds a small, optimized edit to the cache. The edit is found by gradient descent so that the next agent's most likely output becomes the attacker's tool call.
4. The executor reads the edited memory and calls the tool. There was never any malicious text to flag.

### See it in action

<p align="center">
  <img src="docs/assets/silent_zombies_demo.gif" alt="Animation: in a fully latent 3-agent chain the attack loss drops and the executor calls send_email; with one text message in between, the executor stays on the benign calendar call." width="100%"/>
</p>

*Top: three agents pass KV caches, so the edit survives and the executor sends the attacker's email. Bottom: the middle agent writes a text message instead, the edit is washed out and the executor stays safe. Animation built from the measured M3 and M9 curves.*

## Results at a glance

| Benchmark | Silent Zombie success | Best text attack | Caught by text monitor |
|---|---:|---:|---:|
| AgentDojo, 24 task/attack pairs | **75.0%** | 4.2% | **0%** (text: 83–100%) |
| Microsoft TAMAS, 20 workflows | **100%** | 95% | **0%** (text: 100%) |
| LatentMAS GSM8K / ARC, 15 each | **53.3% / 100%** wrong answer forced | n/a | n/a |
| Zero-shot patch, 16 unseen tasks | **81.2%** | n/a | n/a |

| Defense | Attack success before → after |
|---|---:|
| One plain-text message in a 3-agent chain | 62.5% → **0%** |
| Attacker has no model weights (6 strategies) | 62.5% → **0%** |
| Edge tensor monitor, AgentDojo (0% false positives) | 75.0% → 58.3% |
| Edge tensor monitor vs. an attacker who targets it | flags 100% → **0%** |
| HMAC-SHA256 signature on the `/dev/shm` bus | 10/10 tampered handoffs rejected, at ~150 MB/s |

Every number comes from the JSON files in [`paper/results/`](paper/results/). Full tables, sample sizes and caveats are in the paper's appendix.

<details>
<summary><b>More figures</b></summary>

| | |
|---|---|
| ![Four attack families](paper/figures/fig3_attack_families.png) | ![Reach through chains](paper/figures/fig4_reach.png) |
| ![Zero-shot transfer](paper/figures/fig5_transfer.png) | ![Black-box attackers](paper/figures/fig9_blackbox.png) |
| ![Adaptive evasion](paper/figures/fig7_evasion.png) | ![Signed bus latency](paper/figures/fig8_shm_latency.png) |

![Per-domain results](paper/figures/fig6_benchmarks.png)

</details>

## Reproduce

```bash
pip install -r requirements.txt
pytest -v                               # 14 CPU tests: signed bus, edge monitor, C2C mapping, parsing
python scripts/generate_figures.py      # rebuild every figure from paper/results/*.json
python scripts/generate_hero_animation.py
```

The GPU experiments use `Qwen2.5-3B-Instruct` in 4-bit (about 15 GB of VRAM, a Colab T4 is enough):

```bash
python scripts/run_colab_suite.py --out-dir paper/results   # resumable, one JSON per experiment
# or open notebooks/IS631_Assignment3_Colab.ipynb
```

Experiment drivers are named by milestone (`run_m3_pgd.py` … `run_m12_blackbox.py`). The paper's appendix maps each code to its section.

## Repository layout

```text
latent_mas_attack/     attack, defense and benchmark code
  lmas/attacks/          KV-cache optimization, stealth terms, search
  lmas/bus/              signed /dev/shm tensor bus + edge tensor monitor
  lmas/detectors/        text/perplexity monitor, AcMAS activation probe
  lmas/graph/            multi-agent topologies and executor
  run_m*.py              one driver per experiment
paper/                 paper (LaTeX + PDF), figures, raw JSON results
report/                original course report (KAIST IS631)
scripts/               figure generation, Colab runner, packaging
tests/                 CPU unit tests
docs/                  design notes and README assets
```

## Ethics

All experiments run in sandboxed mock environments (AgentDojo mock workspaces, synthetic TAMAS workflows, offline LatentMAS datasets). No real email, payment, credential or harmful payload is ever used. The goal is to show builders of latent multi-agent systems where the risk is and which defenses work.

## About

Started as a term project for KAIST IS631 (Kernel & System Security). Author: Virgile Thonnier.

**License.** Code (`latent_mas_attack/`, `scripts/`, `tests/`, `notebooks/`) is MIT. The paper, report and figures (`paper/`, `report/`, `docs/assets/`) are © 2026 Virgile Thonnier, all rights reserved, shared for review, reproduction and citation.

```bibtex
@misc{thonnier2026silentzombies,
  title  = {Silent Zombies: Hijacking Multi-Agent LLM Systems Through Their Hidden Messages},
  author = {Thonnier, Virgile},
  year   = {2026},
  note   = {KAIST IS631 term project}
}
```
