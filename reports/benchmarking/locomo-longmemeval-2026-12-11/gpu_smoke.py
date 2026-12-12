import sys
from pathlib import Path

import torch
from llama_cpp import Llama, llama_supports_gpu_offload

from ramem.config import load_config, resolve_data_paths
from ramem.memory.embeddings import EmbeddingGemmaEmbedder

config = load_config(sys.argv[1])
assert config.retrieval.embedding_device == "cuda"
assert torch.cuda.is_available()
model_path = config.generation.gguf_path or (
    resolve_data_paths(config)[0].parent
    / "models" / "ramem-gemma-1b" / config.generation.gguf_filename
)
embedder = EmbeddingGemmaEmbedder(
    config.retrieval.embedding_model_id,
    config.retrieval.embedding_dimension,
    device="cuda",
    batch_size=config.retrieval.embedding_batch_size,
)
assert embedder._model.device.type == "cuda"
assert embedder.embed_query("What did the user remember?").shape == (256,)
assert embedder.embed_documents(["An earlier conversation."] * 32).shape == (32, 256)
print("Verified embedding CUDA:", torch.cuda.get_device_name(), torch.__version__, flush=True)
if len(sys.argv) > 2 and sys.argv[2] == "retrieval":
    raise SystemExit(0)
assert config.generation.gpu_layers == -1 and llama_supports_gpu_offload()
model = Llama(
    model_path=str(Path(model_path)),
    n_gpu_layers=-1,
    n_ctx=config.generation.context_length,
    verbose=True,
)
try:
    response = model.create_chat_completion(
        messages=[{"role": "user", "content": "Say hello."}],
        max_tokens=16,
        temperature=0,
    )
    print(response["choices"][0]["message"]["content"])
finally:
    model.close()
print("Verified CUDA:", torch.cuda.get_device_name(), torch.__version__)
