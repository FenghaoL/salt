"""Import-only environment check; does not load weights or perform GPU work."""
import sys,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'external/openvla-mini'),str(ROOT/'external/vq_bet_official')]
os.environ.setdefault('PRISMATIC_DATA_ROOT','/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets')
import torch,torchvision,numpy
import transformers.utils,transformers.utils.import_utils
transformers.utils.is_flash_attn_2_available=lambda:False
transformers.utils.import_utils.is_flash_attn_2_available=lambda:False
from prismatic.models import load
from train_blackwell_benchmark_worker import build
import tensorflow as tf
assert torch.__version__.startswith('2.7.1') and torch.version.cuda=='12.8'
assert numpy.__version__=='1.26.4'
print(json.dumps({'status':'IMPORT_CHECK_PASS','python':sys.executable,'torch':torch.__version__,'cuda':torch.version.cuda,'torchvision':torchvision.__version__,'tensorflow':tf.__version__,'numpy':numpy.__version__,'architectures':torch.cuda.get_arch_list()},indent=2))
