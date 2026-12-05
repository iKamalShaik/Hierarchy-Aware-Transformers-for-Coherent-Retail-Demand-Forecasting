"""Shared Transformer used by M1, M2, and M3."""

from __future__ import annotations

from importlib import import_module


def require_torch():
    try:
        return import_module("torch")
    except ImportError as error:
        raise RuntimeError(
            "Transformer experiments require PyTorch. Install dependencies from requirements.txt."
        ) from error


def build_model(
    input_features: int,
    embedding_sizes: dict[str, int],
    use_static: bool,
    future_features: int,
    horizon: int = 28,
    d_model: int = 32,
    n_heads: int = 4,
    layers: int = 2,
    dropout: float = 0.1,
    lookback: int = 56,
):
    torch = require_torch()
    nn = torch.nn

    class ForecastTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.use_static = use_static
            self.future_features = future_features
            embedding_dims = {"item_id": 8, "dept_id": 4, "cat_id": 4, "store_id": 2, "state_id": 2, "level": 2}
            self.embeddings = nn.ModuleDict({
                name: nn.Embedding(embedding_sizes[name], embedding_dims[name])
                for name in embedding_dims
            }) if use_static else nn.ModuleDict()
            static_width = sum(embedding_dims.values()) if use_static else 0
            self.input_projection = nn.Linear(input_features + static_width, d_model)
            position = torch.arange(lookback, dtype=torch.float32).unsqueeze(1)
            divisor = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-torch.log(torch.tensor(10000.0)) / d_model))
            positional = torch.zeros(1, lookback, d_model)
            positional[0, :, 0::2] = torch.sin(position * divisor)
            positional[0, :, 1::2] = torch.cos(position * divisor)
            self.register_buffer("positional", positional)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
                dropout=dropout, batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.head = nn.Linear(d_model + horizon * future_features, horizon)

        def forward(self, history, static_ids=None, future=None):
            if self.use_static:
                if static_ids is None:
                    raise ValueError("Static identifiers are required for M2/M3")
                embedded = [self.embeddings[name](static_ids[name]) for name in self.embeddings]
                static = torch.cat(embedded, dim=-1).unsqueeze(1).expand(-1, history.shape[1], -1)
                history = torch.cat((history, static), dim=-1)
            encoded = self.encoder(self.input_projection(history) + self.positional[:, :history.shape[1]])
            context = encoded[:, -1]
            if self.future_features:
                if future is None:
                    raise ValueError("Known future calendar features are required for M2/M3")
                if future.ndim == 2:
                    future = future.unsqueeze(0).expand(context.shape[0], -1, -1)
                future_context = future.reshape(future.shape[0], -1)
                context = torch.cat((context, future_context), dim=-1)
            return torch.nn.functional.softplus(self.head(context))

    return ForecastTransformer()