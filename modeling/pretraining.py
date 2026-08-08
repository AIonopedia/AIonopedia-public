"""Pretraining-specific AIonopedia model."""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

from .multimodal import AIonopediaBackboneMixin


class MultiModalLLM(AIonopediaBackboneMixin, nn.Module):
    """AIonopedia model with the objectives used during pretraining."""

    def __init__(self, llm, GNN_dim=256, llm_dim=1024):
        super().__init__()
        self.momentum = 0.995
        self.temp = 0.5
        self.alpha = 0.4

        self._initialize_shared_encoder(llm, gnn_dim=GNN_dim, llm_dim=llm_dim)

        self.llm_m = copy.deepcopy(llm)
        self.GNN_m = copy.deepcopy(self.GNN)
        self.projector_llm_m = copy.deepcopy(self.projector_llm)
        self.projector_gnn_m = copy.deepcopy(self.projector_gnn)
        self.projector_temp_m = copy.deepcopy(self.projector_temp)
        self.embedding_property_m = copy.deepcopy(self.embedding_property)
        self.graph_merge_encoder_m = copy.deepcopy(self.graph_merge_encoder)

        self.segment_embed_temp_m = copy.deepcopy(self.segment_embed_temp)
        self.segment_embed_solute_m = copy.deepcopy(self.segment_embed_solute)
        self.segment_embed_cation_m = copy.deepcopy(self.segment_embed_cation)
        self.segment_embed_anion_m = copy.deepcopy(self.segment_embed_anion)
        self.segment_embed_property_m = copy.deepcopy(self.segment_embed_property)

        for net in [self.llm_m,
                    self.GNN_m,
                    self.projector_llm_m,
                    self.projector_gnn_m,
                    self.projector_temp_m,
                    self.embedding_property_m,
                    self.graph_merge_encoder_m]:
            for param in net.parameters():
                param.requires_grad = False
        for param in [self.segment_embed_temp_m,
                    self.segment_embed_solute_m,
                    self.segment_embed_cation_m,
                    self.segment_embed_anion_m,
                    self.segment_embed_property_m]:
            param.requires_grad = False

        # Historical checkpoint layout: each label contains 64 continuous
        # targets followed by a four-value one-hot task indicator (68 supervised
        # values), whereas the model emits seven classification logits after the
        # 64 regression outputs. Targets therefore use class indices 0-3 only;
        # the remaining three logits still participate as negatives in the
        # seven-class cross-entropy denominator. Retaining 71 outputs reproduces
        # the released pretraining objective.
        self.fc_out = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 71),
        )
        self._initialize_cross_modal_decoders()

        self.gtm_head = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2)
        )

        # Reproducibility note: these queues have shape [feature_dim, queue_size].
        # In the released eight-process DDP run they remained registered buffers,
        # with the default buffer broadcast and no cross-rank feature gathering.
        # Consequently, queue history that persisted across synchronization
        # boundaries was dominated by rank 0 rather than pooled from all ranks.
        # This historical distributed behavior is retained for checkpoint fidelity.
        self.queue_size = 65536
        self.register_buffer("llm_queue", F.normalize(torch.randn(256, self.queue_size), dim=0))
        self.register_buffer("gnn_queue", F.normalize(torch.randn(256, self.queue_size), dim=0))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

        self.lm_proj = nn.Linear(256, self.llm.config.hidden_size)
        self.lm_head = nn.Linear(
            self.llm.config.hidden_size,
            self.llm.config.vocab_size,
            bias=False,
        )

        # Tie the auxiliary language-model head to the base-model embeddings.
        self.lm_head.weight = self.llm.get_input_embeddings().weight

    @torch.no_grad()
    def _momentum_update(self):
        for param_q, param_k in zip(self.llm.parameters(), self.llm_m.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.GNN.parameters(), self.GNN_m.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.projector_llm.parameters(), self.projector_llm_m.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.projector_gnn.parameters(), self.projector_gnn_m.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.projector_temp.parameters(), self.projector_temp_m.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.embedding_property.parameters(), self.embedding_property_m.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.graph_merge_encoder.parameters(), self.graph_merge_encoder_m.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

        # Reproducibility note: iterating over each (1, 256) Parameter produces a
        # row view, and reassigning that view's ``.data`` does not write the EMA
        # result back to the parent Parameter. The five momentum segment
        # embeddings therefore remain at their initial values. This no-op mirrors
        # the released training code and is retained for checkpoint fidelity.
        for param_q, param_k in zip(self.segment_embed_temp, self.segment_embed_temp_m):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.segment_embed_solute, self.segment_embed_solute_m):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.segment_embed_cation, self.segment_embed_cation_m):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.segment_embed_anion, self.segment_embed_anion_m):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        for param_q, param_k in zip(self.segment_embed_property, self.segment_embed_property_m):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, llm_feat_m, gnn_feat_m):
        batch_size = llm_feat_m.shape[0]
        ptr = int(self.queue_ptr)
        if ptr + batch_size > self.queue_size:
            first_part = self.queue_size - ptr
            second_part = batch_size - first_part
            self.llm_queue[:, ptr:] = llm_feat_m[:first_part].T
            self.llm_queue[:, :second_part] = llm_feat_m[first_part:].T
            self.gnn_queue[:, ptr:] = gnn_feat_m[:first_part].T
            self.gnn_queue[:, :second_part] = gnn_feat_m[first_part:].T
            self.queue_ptr[0] = second_part
        else:
            self.llm_queue[:, ptr:ptr+batch_size] = llm_feat_m.T
            self.gnn_queue[:, ptr:ptr+batch_size] = gnn_feat_m.T
            self.queue_ptr[0] = (ptr + batch_size) % self.queue_size

    def forward(self, solute_graph, cation_graph, anion_graph, temp, property, input_ids=None, inputs_embeds=None, attention_mask=None,
                reg_labels=None, **kwargs):
        device = input_ids.device
        solute_graph = solute_graph.to(device, non_blocking=True)
        cation_graph = cation_graph.to(device, non_blocking=True)
        anion_graph = anion_graph.to(device, non_blocking=True)
        graph_embeddings_batch, graph_padding_mask, batch_size = self.complete_graph_encoder(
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

        outputs = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs,
        )
        lm_embeddings = outputs.hidden_states[-1]
        projected_lm_embeddings = self.projector_llm(lm_embeddings)

        if attention_mask is not None:
            llm_padding_mask = (attention_mask == 0)
        else:
            llm_padding_mask = None

        llm_seq_lengths = (~llm_padding_mask).sum(dim=1) - 1
        graph_seq_lengths = (~graph_padding_mask).sum(dim=1) - 1

        llm_output = projected_lm_embeddings[torch.arange(batch_size), llm_seq_lengths]
        gnn_output = graph_embeddings_batch[torch.arange(batch_size), graph_seq_lengths]

        decoder_output_lm, decoder_output_gnn = self.decoder_output(
            projected_lm_embeddings,
            graph_embeddings_batch,
            llm_padding_mask,
            graph_padding_mask,
        )

        final_tokens_llm = decoder_output_lm[torch.arange(batch_size), llm_seq_lengths]
        final_tokens_gnn = decoder_output_gnn[torch.arange(batch_size), graph_seq_lengths]

        final_tokens = torch.cat([final_tokens_llm, final_tokens_gnn], dim=1)
        regression_logits = self.fc_out(final_tokens)

        current_llm_feat = F.normalize(llm_output, dim=-1)
        current_gnn_feat = F.normalize(gnn_output, dim=-1)

        sim_matrix = torch.matmul(current_llm_feat, current_gnn_feat.T)
        with torch.no_grad():
            weights_llm2gnn = F.softmax(sim_matrix, dim=1)
            weights_gnn2llm = F.softmax(sim_matrix, dim=0)
            weights_llm2gnn.fill_diagonal_(0)
            weights_gnn2llm.fill_diagonal_(0)

        # Reproducibility note: a conventional cross-modal sampler would use
        # graph-to-text weights when selecting replacement text and text-to-graph
        # weights when selecting replacement graphs. The released pretraining run
        # used the index assignment below, which is retained here to preserve the
        # published checkpoint trajectory.

        llm_neg_indices = torch.tensor(
            [torch.multinomial(weights_llm2gnn[i], 1).item() for i in range(batch_size)],
            device=projected_lm_embeddings.device,
        )
        gnn_neg_indices = torch.tensor(
            [torch.multinomial(weights_gnn2llm[:, i], 1).item() for i in range(batch_size)],
            device=projected_lm_embeddings.device,
        )

        # Reproducibility note: in a general-purpose implementation, each
        # padding mask would normally be permuted together with its sampled
        # embedding sequence. The released run retained masks in the original
        # batch order for both negative branches, so the same association is
        # preserved here rather than changing the historical GTM computation.
        neg_projected_lm = projected_lm_embeddings[llm_neg_indices]
        neg_llm_seq_lengths = llm_seq_lengths[llm_neg_indices]

        negative_decoder_output_llm_1, negative_decoder_output_gnn_1 = self.decoder_output(
            neg_projected_lm,
            graph_embeddings_batch,
            llm_padding_mask,
            graph_padding_mask,
        )

        neg_tokens_llm_1 = negative_decoder_output_llm_1[torch.arange(batch_size), neg_llm_seq_lengths]
        neg_tokens_gnn_1 = negative_decoder_output_gnn_1[torch.arange(batch_size), graph_seq_lengths]
        neg_pair1 = torch.cat([neg_tokens_llm_1, neg_tokens_gnn_1], dim=1)

        neg_graph_embeddings = graph_embeddings_batch[gnn_neg_indices]
        neg_graph_seq_lengths = graph_seq_lengths[gnn_neg_indices]

        negative_decoder_output_llm_2, negative_decoder_output_gnn_2 = self.decoder_output(
            projected_lm_embeddings,
            neg_graph_embeddings,
            llm_padding_mask,
            graph_padding_mask,
        )

        neg_tokens_llm_2 = negative_decoder_output_llm_2[torch.arange(batch_size), llm_seq_lengths]
        neg_tokens_gnn_2 = negative_decoder_output_gnn_2[torch.arange(batch_size), neg_graph_seq_lengths]
        neg_pair2 = torch.cat([neg_tokens_llm_2, neg_tokens_gnn_2], dim=1)

        pos_pair = torch.cat([final_tokens_llm, final_tokens_gnn], dim=1)

        gtm_input = torch.cat([pos_pair, neg_pair1, neg_pair2], dim=0)
        gtm_labels = torch.cat([
            torch.ones(batch_size, dtype=torch.long, device=gtm_input.device),
            torch.zeros(2 * batch_size, dtype=torch.long, device=gtm_input.device),
        ], dim=0)
        gtm_logits = self.gtm_head(gtm_input)

        # Historical checkpoint-reproduction behavior: this block also runs
        # during Trainer evaluation, so monitoring batches update the momentum
        # encoders and queues. Do not guard it with ``self.training`` when
        # reproducing the released pretraining trajectory.
        with torch.no_grad():
            self._momentum_update()
            momentum_outputs = self.llm_m(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                **kwargs,
            )
            momentum_lm_embeddings = momentum_outputs.hidden_states[-1]
            momentum_projected_lm_embeddings = self.projector_llm_m(momentum_lm_embeddings)
            momentum_llm_feat = F.normalize(
                momentum_projected_lm_embeddings[torch.arange(batch_size), llm_seq_lengths],
                dim=-1,
            )

            momentum_graph_embeddings_batch, _, _ = self.complete_graph_encoder(
                self.GNN_m,
                self.projector_gnn_m,
                self.projector_temp_m,
                self.embedding_property_m,
                self.graph_merge_encoder_m,
                self.segment_embed_temp_m,
                self.segment_embed_solute_m,
                self.segment_embed_cation_m,
                self.segment_embed_anion_m,
                self.segment_embed_property_m,
                solute_graph,
                cation_graph,
                anion_graph,
                temp,
                property,
            )

            momentum_gnn_feat = F.normalize(
                momentum_graph_embeddings_batch[torch.arange(batch_size), graph_seq_lengths],
                dim=-1,
            )

            # Reproducibility note: the released run enqueued the current momentum
            # features before constructing the contrastive bank. Each current
            # positive therefore appears once in the explicit batch prefix and
            # once in the newly written queue positions. Retain this ordering to
            # preserve the historical contrastive objective.
            self._dequeue_and_enqueue(momentum_llm_feat, momentum_gnn_feat)

            llm_feat_all = torch.cat([momentum_llm_feat.t(), self.llm_queue.clone().detach()], dim=1)
            gnn_feat_all = torch.cat([momentum_gnn_feat.t(), self.gnn_queue.clone().detach()], dim=1)

            sim_llm2gnn_m = momentum_llm_feat @ gnn_feat_all / self.temp
            sim_gnn2llm_m = momentum_gnn_feat @ llm_feat_all / self.temp
            sim_targets = torch.zeros_like(sim_llm2gnn_m)
            sim_targets.fill_diagonal_(1)

            sim_llm2gnn_targets = self.alpha * F.softmax(sim_llm2gnn_m, dim=1) + (1 - self.alpha) * sim_targets
            sim_gnn2llm_targets = self.alpha * F.softmax(sim_gnn2llm_m, dim=1) + (1 - self.alpha) * sim_targets

        sim_t2g = current_llm_feat @ gnn_feat_all / self.temp
        sim_g2t = current_gnn_feat @ llm_feat_all / self.temp

        loss_t2g = -torch.sum(F.log_softmax(sim_t2g, dim=1) * sim_llm2gnn_targets, dim=1).mean()
        loss_g2t = -torch.sum(F.log_softmax(sim_g2t, dim=1) * sim_gnn2llm_targets, dim=1).mean()
        momentum_loss = (loss_t2g + loss_g2t) / 2

        logits = self.lm_head(self.lm_proj(decoder_output_lm))

        # Align each position with the following text token and ignore padding.
        labels = input_ids.clone()
        labels[input_ids == self.llm.config.pad_token_id] = -100
        labels = torch.cat([
            labels[:, 1:],
            input_ids.new_full((batch_size, 1), -100),
        ], dim=1)

        # decoder_output_lm contains text positions only.
        gtg_loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
        )

        return {
            "regression_logits": regression_logits,
            "gtm_labels": gtm_labels,
            "gtm_logits": gtm_logits,
            "momentum_loss": momentum_loss,
            "gtg_loss": gtg_loss,
        }
