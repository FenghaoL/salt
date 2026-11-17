"""Check training-side components on GPU: base VLM, flash-attn, and residual VQ."""
import torch
from pathlib import Path
from prismatic.models.load import load
from vector_quantize_pytorch import ResidualVQ
print("gpu", torch.cuda.get_device_name(0))
vlm = load(Path("/home/bcsu/cs595final/salt/checkpoints/minivla/prism-qwen25-extra-dinosiglip-224px-0_5b")).to("cuda")
print("base VLM ok", type(vlm).__name__, type(vlm.llm_backbone).__name__, "attn:", vlm.llm_backbone.llm.config._attn_implementation)
rvq = ResidualVQ(dim=128, num_quantizers=7, codebook_size=256).cuda()
_, idx, _ = rvq(torch.randn(4, 8, 128).cuda())
print("residual VQ ok", idx.shape)
print("VERIFY_TRAIN_OK")
