"""Fine-tuning model built on the shared AIonopedia multimodal backbone."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch_geometric.data import Batch

from .multimodal import AIonopediaBackboneMixin


class MultiModalLLM(AIonopediaBackboneMixin, nn.Module):
    """AIonopedia backbone with a newly initialized scalar regression head."""

    # The model computes an ordinary mean MSE internally. Prevent recent Trainer
    # versions from forwarding num_items_in_batch through **kwargs to Qwen.
    accepts_loss_kwargs = False

    def __init__(self, llm: nn.Module, gnn_dim: int = 256, llm_dim: int = 1024):
        super().__init__()
        self._initialize_shared_encoder(llm, gnn_dim=gnn_dim, llm_dim=llm_dim)
        self.fc_out = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 1),
        )
        self._initialize_cross_modal_decoders()

    def forward(
        self,
        solute_graph: Batch,
        cation_graph: Batch,
        anion_graph: Batch,
        temp: torch.Tensor,
        property: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        kwargs.pop("num_items_in_batch", None)
        device = input_ids.device
        solute_graph = solute_graph.to(device, non_blocking=True)
        cation_graph = cation_graph.to(device, non_blocking=True)
        anion_graph = anion_graph.to(device, non_blocking=True)
        graph_embeddings, graph_padding_mask, batch_size = self.encode_graphs(
            solute_graph,
            cation_graph,
            anion_graph,
            temp,
            property,
        )

        outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs,
        )
        projected_lm_embeddings = self.projector_llm(outputs.hidden_states[-1])
        llm_padding_mask = attention_mask == 0
        llm_sequence_lengths = (~llm_padding_mask).sum(dim=1) - 1
        graph_sequence_lengths = (~graph_padding_mask).sum(dim=1) - 1

        decoder_output_lm, decoder_output_gnn = self.decoder_output(
            projected_lm_embeddings,
            graph_embeddings,
            llm_padding_mask,
            graph_padding_mask,
        )
        batch_indices = torch.arange(batch_size, device=device)
        final_tokens_lm = decoder_output_lm[
            batch_indices,
            llm_sequence_lengths,
        ]
        final_tokens_gnn = decoder_output_gnn[
            batch_indices,
            graph_sequence_lengths,
        ]
        logits = self.fc_out(torch.cat([final_tokens_lm, final_tokens_gnn], dim=1))

        result = {"logits": logits}
        if labels is not None:
            result["loss"] = nn.functional.mse_loss(
                logits.view(-1),
                labels.view(-1),
            )
        return result

