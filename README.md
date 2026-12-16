# in-context-probing

Can a robot work out an unfamiliar object's hidden physical properties (mass, friction,
fragility) from its own interaction, within one episode and with fixed weights, and learn to
probe on purpose when probing pays off?

Test bed: a Franka arm lifting balls with hidden properties, in Isaac Lab 2.3.2 on Modal.
Plan of record: [`docs/proposal.md`](docs/proposal.md). Decisions and results:
[`docs/decisions.md`](docs/decisions.md).

## Setup

```bash
uv sync
uv run pytest
```

Simulation runs on [Modal](https://modal.com); the image is defined in `src/icp/modal_images.py`.
