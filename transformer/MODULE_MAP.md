# Module map

- _config.tg validates decoder dimensions and configuration.
- _model.tg loads weights and owns forward inference and KV cache state.
- _ops.tg and _smath.tg provide scalar operations.
- _grad.tg and _backward.tg implement reference derivatives.
