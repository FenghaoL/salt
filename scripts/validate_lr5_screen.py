"""Compare a screening checkpoint and the constant-LR baseline on fixed val chunks."""
import os
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
import transformers.utils
import transformers.utils.import_utils
transformers.utils.is_flash_attn_2_available=lambda:False
transformers.utils.import_utils.is_flash_attn_2_available=lambda:False
import argparse
import gc
import hashlib
import io
import json
from pathlib import Path
from resume_state import atomic_json
from validate_bridge_val import validation_episodes, score_batch
from eval_minivla_simpler import Policy

def score(run, output):
    import numpy as np
    import torch
    import tensorflow as tf
    from PIL import Image
    from bridge27575_stream import setup_runtime
    from prismatic.vla.datasets.datasets import RLDSBatchTransform
    from prismatic.util.data_utils import PaddedCollatorForActionPrediction
    setup_runtime(7,int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
    config=json.loads((run/'run.json').read_text())['training']
    stats=json.loads(Path(config['statistics']).read_text())
    data,_=validation_episodes(config,stats,2)
    policy=Policy(run,'bf16','cuda:0',mmap=True)
    tok=policy.model.llm_backbone.tokenizer
    transform=RLDSBatchTransform(policy.action_tokenizer,tok,policy.model.vision_backbone.get_image_transform(),policy.model.llm_backbone.prompt_builder_fn)
    collate=PaddedCollatorForActionPrediction(min(tok.model_max_length,2048),tok.pad_token_id)
    totals={k:0 for k in ['supervised_tokens','nll_sum','action_tokens','correct_action_tokens','exact_code_chunks']}
    digest=hashlib.sha256(); frames=0
    for episode_index,episode in enumerate(data.take(1024).as_numpy_iterator()):
        valid=[i for i,x in enumerate(episode['task']['language_instruction']) if x!=b'']
        if not valid: continue
        indices=[valid[i] for i in np.linspace(0,len(valid)-1,min(4,len(valid)),dtype=int)]
        batch=[]
        for index in indices:
            record=tf.nest.map_structure(lambda x:x[index],episode)
            image=Image.open(io.BytesIO(record['observation']['image_primary'][0])).convert('RGB')
            record['observation']['image_primary']=np.asarray(image.resize((224,224)))[None]
            batch.append(transform(record));digest.update(f'{episode_index}:{index}\n'.encode())
        result=score_batch(policy,collate(batch)); frames+=len(batch)
        for key in totals: totals[key]+=result[key]
    result=dict(checkpoint=policy.checkpoint,step=policy.step,split='val',trajectory_prefix=1024,max_frames_per_trajectory=4,frames=frames,sample_sha256=digest.hexdigest(),statistics_sha256=config['statistics_sha256'],dtype='bf16',**totals)
    result['cross_entropy']=totals['nll_sum']/totals['supervised_tokens']
    result['action_token_accuracy']=totals['correct_action_tokens']/totals['action_tokens']
    atomic_json(output,result)
    print('FIXED_VAL_RESULT',json.dumps(result),flush=True)
    del policy,data;gc.collect();torch.cuda.empty_cache()
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output',type=Path);a=p.parse_args()
    # One model per process invocation avoids changing TensorFlow runtime settings twice.
    score(a.run_dir,a.output or a.run_dir/'screen-validation.json')
