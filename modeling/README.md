# Model architecture

The model definitions are grouped here so that the complete architecture can be
read without moving back and forth between the training pipelines:

- `multimodal.py` contains checkpoint-compatible components shared by both stages;
- `pretraining.py` defines the pretraining `MultiModalLLM`; and
- `finetuning.py` defines the fine-tuning `MultiModalLLM`.

The shared components are:

- the four-layer graph transformer;
- graph, language, and temperature projectors;
- property and segment embeddings;
- the graph merge encoder; and
- the two cross-modal decoders.

The shared implementation assigns these modules directly to each stage-specific
`nn.Module`. Historical public attributes such as `GNN`, `projector_llm`,
`graph_merge_encoder`, and `decoder1` therefore remain unchanged, as do the modular
checkpoint filenames.

The two `MultiModalLLM` classes remain separate because their objectives and output
heads differ. `pretraining.py` contains the momentum encoders, contrastive queues,
auxiliary heads, and pretraining forward pass. `finetuning.py` contains the scalar
regression head, regression forward pass, and MSE loss. The training scripts import
these models and focus on data loading, optimization, evaluation, and distributed
execution.
