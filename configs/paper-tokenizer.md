# Tokenizer baseline and paper training order

Paper: https://arxiv.org/html/2608.10484v1 (Sections 4, 5.1, Appendix I).

The paper separates tokenizer learning from downstream VLA policy learning:

1. Reconstruction-only VQ-VAE learns action reconstruction / quantization.
2. SALT uses the same residual-VQ family but also trains with instruction
   generation through a **frozen** language model. Gradients reach the action
   encoder and codebooks; the language-model weights are not optimized.
3. After tokenizer training, freeze the tokenizer and train MiniVLA to predict
   its discrete code IDs from images and instructions.

Thus VQ-VAE and MiniVLA policy weights are not jointly optimized end-to-end.
The policy budget is 15,000 gradient updates at global batch 128, starting from
the base VLM without prior robot-action pretraining.

Current reconstruction-only baseline uses the official MiniVLA-linked artifact:

- HF repository: `Stanford-ILIAD/pretrain_vq`
- Revision: `30ef2227f97dde1abb6d522ea80af85384235008`
- Subdirectory: `pretrain_modvq+mx-bridge_dataset+fach-7+ng-7+nemb-256+nlatent-512`
- Local directory: `checkpoints/tokenizer/bridge_vqvae`
- 8-step chunks, 7-D actions, 7 residual groups, 256 codes/group, latent 512.
- VQ-BeT source commit: `09d4851288ca5deaaa1ab367a208e520f8ee9a84`
- Checkpoint/config hashes: `checkpoints/tokenizer/bridge_vqvae/provenance.json`.

Appendix I names the Stanford Bridge tokenizer but does not give an exact HF
revision. This is the published tokenizer linked by MiniVLA and matches the
stated baseline chunk/group/code sizes; bit-for-bit identity with an unpublished
SALT experiment cannot be asserted. It is **not** a language-aligned SALT checkpoint.

The environment imports VQ-BeT's bundled `vector_quantize_pytorch` code via
`scripts/env.sh`, so its implementation stays paired with the VQ-BeT module.
The independently installed PyPI distribution is retained without overwriting
its files. Source paths and commits should be checked for reproducible runs.

`estimate_a40.py` now defaults to the Bridge VQ tokenizer, effective batch 128
(microbatch 2, accumulation 64), and a 15k-update projection. It checks the real
action chunk -> 7 code IDs -> 8x7 reconstruction and the Qwen extra-token
round-trip. Encoder, decoder, and codebook states are compared before and after
the policy pilot to verify that the tokenizer is frozen.

Verification job `65275335` completed on A40 (`gl1522`) with exit `0:0` in
4 minutes 26 seconds. The real Bridge action-chunk encode/decode checks and
Qwen token-ID round-trip passed. All tokenizer parameters were frozen, and
encoder/decoder/codebook state dictionaries were bitwise unchanged after
MiniVLA updates. Report: `outputs/a40-estimate-65275335.json`.

At microbatch 2 / accumulation 64 (global batch 128), the mean of 10 measured
updates after 3 warmups was 14.688 seconds, with 23.22 GiB peak allocated GPU
memory. The 15,000-update policy budget extrapolates to 61.2 hours, or 70.4 hours
with the configurable 15% planning allowance. This is the VQ baseline policy
pilot, not a measured SALT-tokenizer training time or an exact production runtime.
