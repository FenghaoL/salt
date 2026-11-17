"""Read cumulative offline validation metrics; no GPU or scheduler query."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=Path(
    '/scratch/si630w26_class_root/si630w26_class/bcsu/salt/eval/bridge_vq_minivla-val6872-v100-fp32'))
args=parser.parse_args()
path=args.output/'progress.json'
if not path.exists():
    print('尚无已保存进度；可能仍在排队或加载模型。')
else:
    data=json.loads(path.read_text())
    protocol_path=args.output/'protocol.json'
    protocol=json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    target=protocol.get('target_trajectories',6872)
    done=data['completed_trajectories']
    print(f"轨迹进度：{done}/{target}（{100*done/target:.2f}%）；进度文件状态：{data['state']}")
    for name,correct,total in [
        ('累计动作token准确率',data['correct_action_tokens'],data['action_tokens']),
        ('累计7码全部匹配率',data.get('exact_code_chunks',0),data['frames'])]:
        print(f'{name}：{correct}/{total} = {100*correct/total:.4f}%' if total else f'{name}：暂无监督样本')
    if data['supervised_tokens']:
        print(f"累计验证交叉熵：{data['nll_sum']/data['supervised_tokens']:.6f}")
    if data.get('vq_action_values'):
        print(f"累计VQ重建L1：{data['vq_l1_sum']/data['vq_action_values']:.6f}")
    print('以上是离线预测/重建指标，不是机器人任务成功率。')
