"""Learning rate indexed by completed optimizer updates, preserved across resumes."""
import math

def lr_multiplier(step, config):
    if config['schedule'] == 'constant':
        return 1.0
    warmup = config['warmup_steps']
    # A nonzero first update; peak is reached by the warmup-th update.
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, config['target_steps'] - warmup - 1)))
    floor = config['min_learning_rate'] / config['learning_rate']
    return floor + (1-floor) * 0.5 * (1 + math.cos(math.pi * progress))
