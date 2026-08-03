"""Checkpoint-compatible multimodal backbone shared by training stages.

The mixin assigns modules directly to its ``nn.Module`` subclass so historical
attribute names such as ``GNN``, ``projector_llm``, and ``decoder1`` remain
unchanged. Pretraining and fine-tuning keep separate model classes and forward
passes; only the architecture that they genuinely share lives here.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.nn import TransformerConv


class GraphTransformerRegressor(nn.Module):
    """Encode molecular graph nodes while incorporating edge features."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 4,
        in_channels: int = 35,
        edge_dim: int = 11,
    ) -> None:
        super().__init__()
        self.conv1 = TransformerConv(
            in_channels=in_channels,
            out_channels=hidden_dim,
            heads=num_heads,
            edge_dim=edge_dim,
            concat=True,
            dropout=0.1,
        )
        self.conv2 = TransformerConv(
            in_channels=hidden_dim * num_heads,
            out_channels=hidden_dim,
            heads=num_heads,
            edge_dim=edge_dim,
            concat=True,
            dropout=0.1,
        )
        self.conv3 = TransformerConv(
            in_channels=hidden_dim * num_heads,
            out_channels=hidden_dim,
            heads=num_heads,
            edge_dim=edge_dim,
            concat=True,
            dropout=0.1,
        )
        self.conv4 = TransformerConv(
            in_channels=hidden_dim * num_heads,
            out_channels=hidden_dim,
            heads=1,
            edge_dim=edge_dim,
            concat=False,
            dropout=0.1,
        )
        self.relu = nn.ReLU()

    def forward(self, x, edge_index, edge_attr):
        x = self.relu(self.conv1(x, edge_index, edge_attr=edge_attr))
        x = self.relu(self.conv2(x, edge_index, edge_attr=edge_attr))
        x = self.relu(self.conv3(x, edge_index, edge_attr=edge_attr))
        return self.relu(self.conv4(x, edge_index, edge_attr=edge_attr))


class AIonopediaBackboneMixin:
    """Initialize and operate the architecture shared by both training stages.

    Subclasses must also inherit from ``torch.nn.Module`` and call
    ``_initialize_shared_encoder`` followed, at the historically appropriate
    point in their constructor, by ``_initialize_cross_modal_decoders``.
    """

    def _initialize_shared_encoder(
        self,
        llm: nn.Module,
        *,
        gnn_dim: int = 256,
        llm_dim: int = 1024,
    ) -> None:
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=4,
            dim_feedforward=4 * 256,
            dropout=0.1,
            activation="relu",
            batch_first=True,
        )

        self.llm = llm
        self.GNN = GraphTransformerRegressor(hidden_dim=gnn_dim)
        self.projector_llm = nn.Sequential(
            nn.Linear(llm_dim, llm_dim),
            nn.ReLU(),
            nn.Linear(llm_dim, 256),
        )
        self.projector_gnn = nn.Sequential(
            nn.Linear(gnn_dim, gnn_dim),
            nn.ReLU(),
            nn.Linear(gnn_dim, 256),
        )
        self.projector_temp = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
        )
        self.embedding_property = nn.Embedding(7, 256)
        self.graph_merge_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=3,
        )

        self.segment_embed_temp = nn.Parameter(torch.randn(1, 256))
        self.segment_embed_solute = nn.Parameter(torch.randn(1, 256))
        self.segment_embed_cation = nn.Parameter(torch.randn(1, 256))
        self.segment_embed_anion = nn.Parameter(torch.randn(1, 256))
        self.segment_embed_property = nn.Parameter(torch.randn(1, 256))

    def _initialize_cross_modal_decoders(self) -> None:
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=256,
            nhead=4,
            dim_feedforward=4 * 256,
            dropout=0.1,
            activation="relu",
            batch_first=True,
        )
        self.decoder1 = nn.TransformerDecoder(decoder_layer, num_layers=3)
        self.decoder2 = nn.TransformerDecoder(decoder_layer, num_layers=3)

    @staticmethod
    def build_subsequent_mask(size: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones(size, size, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def complete_graph_encoder(
        self,
        GNN,
        projector_gnn,
        projector_temp,
        embedding_property,
        graph_merge_encoder,
        segment_embed_temp,
        segment_embed_solute,
        segment_embed_cation,
        segment_embed_anion,
        segment_embed_property,
        solute_graph,
        cation_graph,
        anion_graph,
        temp,
        property,
    ):
        """Encode a graph batch with either online or momentum modules."""
        cation_embed = projector_gnn(
            GNN(cation_graph.x, cation_graph.edge_index, cation_graph.edge_attr)
        )
        batch_size = int(cation_graph.batch.max().item()) + 1
        cation_embed_list = [
            cation_embed[cation_graph.batch == index]
            for index in range(batch_size)
        ]

        anion_embed = projector_gnn(
            GNN(anion_graph.x, anion_graph.edge_index, anion_graph.edge_attr)
        )
        anion_embed_list = []
        for index in range(batch_size):
            mask = anion_graph.batch == index
            if mask.sum() == 0:
                # Preserve the historical float32 empty tensor. Although it has
                # no elements, it promotes the combined graph sequence to
                # float32 and therefore reproduces the numerical path used by
                # the released checkpoints.
                anion_embed_list.append(
                    torch.empty(
                        0,
                        anion_embed.size(1),
                        device=anion_embed.device,
                        dtype=torch.float32,
                    )
                )
            else:
                anion_embed_list.append(anion_embed[mask])

        solute_embed = projector_gnn(
            GNN(solute_graph.x, solute_graph.edge_index, solute_graph.edge_attr)
        )
        solute_embed_list = []
        for index in range(batch_size):
            mask = solute_graph.batch == index
            if mask.sum() == 0:
                # See the compatibility note for anion_embed_list above.
                solute_embed_list.append(
                    torch.empty(
                        0,
                        solute_embed.size(1),
                        device=solute_embed.device,
                        dtype=torch.float32,
                    )
                )
            else:
                solute_embed_list.append(solute_embed[mask])

        graph_sequences = []
        sequence_lengths = []
        for index in range(batch_size):
            temperature_token = (
                projector_temp(temp[index].unsqueeze(-1))
                + segment_embed_temp
            )
            property_token = (
                embedding_property(property[index].unsqueeze(-1))
                + segment_embed_property
            )
            graph_sequence = torch.cat(
                [
                    temperature_token,
                    solute_embed_list[index] + segment_embed_solute,
                    cation_embed_list[index] + segment_embed_cation,
                    anion_embed_list[index] + segment_embed_anion,
                    property_token,
                ],
                dim=0,
            )
            graph_sequences.append(graph_sequence)
            sequence_lengths.append(graph_sequence.size(0))

        graph_embeddings = pad_sequence(
            graph_sequences,
            batch_first=True,
            padding_value=0,
        )
        graph_padding_mask = torch.zeros(
            batch_size,
            graph_embeddings.size(1),
            dtype=torch.bool,
            device=graph_embeddings.device,
        )
        for index, length in enumerate(sequence_lengths):
            if length < graph_embeddings.size(1):
                graph_padding_mask[index, length:] = True

        graph_embeddings = graph_merge_encoder(
            graph_embeddings,
            src_key_padding_mask=graph_padding_mask,
        )
        return graph_embeddings, graph_padding_mask, batch_size

    def encode_graphs(
        self,
        solute_graph,
        cation_graph,
        anion_graph,
        temp,
        property,
    ):
        """Encode graphs with the model's online (non-momentum) modules."""
        return self.complete_graph_encoder(
            self.GNN,
            self.projector_gnn,
            self.projector_temp,
            self.embedding_property,
            self.graph_merge_encoder,
            self.segment_embed_temp,
            self.segment_embed_solute,
            self.segment_embed_cation,
            self.segment_embed_anion,
            self.segment_embed_property,
            solute_graph,
            cation_graph,
            anion_graph,
            temp,
            property,
        )

    def decoder_output(
        self,
        projected_lm_embeddings,
        graph_embeddings,
        llm_padding_mask,
        graph_padding_mask,
    ):
        causal_mask = self.build_subsequent_mask(
            projected_lm_embeddings.size(1),
            projected_lm_embeddings.device,
        )
        decoder_output_lm = self.decoder1(
            tgt=projected_lm_embeddings,
            memory=graph_embeddings,
            tgt_mask=causal_mask,
            memory_mask=None,
            tgt_key_padding_mask=llm_padding_mask,
            memory_key_padding_mask=graph_padding_mask,
        )
        decoder_output_gnn = self.decoder2(
            tgt=graph_embeddings,
            memory=projected_lm_embeddings,
            tgt_mask=None,
            memory_mask=None,
            tgt_key_padding_mask=graph_padding_mask,
            memory_key_padding_mask=llm_padding_mask,
        )
        return decoder_output_lm, decoder_output_gnn
