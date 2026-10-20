"""Load the authentic Prismatic miniVLA base; do not substitute action-pretrained VLA."""
import json
import os
from pathlib import Path
import sys
import torch


def load_base(base_dir='models/minivla-base', train=False, freeze_vision=True):
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'third_party/openvla-mini'))
    os.environ.setdefault('PRISMATIC_DATA_ROOT',str(root/'data'))
    os.environ.setdefault('HF_HOME',str(root/'models/hf-cache'))
    from prismatic.models.materialize import get_vision_backbone_and_transform
    from prismatic.models.backbones.llm.qwen25 import Qwen25LLMBackbone,QWEN25_MODELS
    from prismatic.models.vlms import PrismaticVLM
    base_dir=Path(base_dir)
    cfg=json.loads((base_dir/'config.json').read_text())['model']
    QWEN25_MODELS[cfg['llm_backbone_id']]['hf_hub_path']=str(root/'models/Qwen2.5-0.5B')
    vision,_=get_vision_backbone_and_transform(cfg['vision_backbone_id'],cfg['image_resize_strategy'],1)
    # Instantiate from config; complete LM weights are restored from the native VLM checkpoint.
    llm=Qwen25LLMBackbone(cfg['llm_backbone_id'],llm_max_length=cfg.get('llm_max_length',2048),inference_mode=True,use_flash_attention_2=False,num_extra_tokens=256)
    checkpoint=base_dir/'checkpoints/step-020792-epoch-01-loss=0.5268.pt'
    model=PrismaticVLM.from_pretrained(checkpoint,cfg['model_id'],vision,llm,arch_specifier=cfg['arch_specifier'],freeze_weights=not train)
    if train:
        model.freeze_backbones('vla-train' if freeze_vision else 'vla-full-train')
        model.llm_backbone.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    return model


def action_prompt(model,instruction):
    builder=model.get_prompt_builder()
    builder.add_turn(role='human',message=f'What action should the robot take to {instruction.lower()}?')
    return builder.get_prompt()


@torch.inference_mode()
def predict_chunk(model,adapter,image,instruction):
    from salt_repro.data import unnormalize
    tokenizer=model.llm_backbone.tokenizer
    device=next(model.parameters()).device
    ids=tokenizer(action_prompt(model,instruction),return_tensors='pt').input_ids.to(device)
    pix=model.vision_backbone.get_image_transform()(image)
    pix={k:v[None].to(device) for k,v in pix.items()}
    # Explicit autoregression avoids version-dependent GenerationMixin changes.
    # Every residual group uses the shared 256-symbol action alphabet.
    low=adapter.tokenizer_len-adapter.n_bins; high=adapter.tokenizer_len
    output=[]
    for _ in range(adapter.vq.config['groups']):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(input_ids=ids,pixel_values=pix,use_cache=False).logits[:,-1]
        next_id=logits[:,low:high].argmax(-1)+low
        output.append(int(next_id)); ids=torch.cat([ids,next_id[:,None]],1)
    normalized=adapter.decode_token_ids_to_action_chunks(output)[0]
    return unnormalize(normalized,adapter.normalization)
