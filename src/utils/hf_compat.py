"""Make TrainingArguments construction robust across transformers versions (4.x and 5.x)."""
from __future__ import annotations
import inspect


def make_training_args(cls, **kw):
    """Instantiate ``cls`` (TrainingArguments / Seq2SeqTrainingArguments) dropping or renaming
    arguments the installed version does not know about.

    * warmup_ratio  -> warmup_steps (float in [0,1) means a ratio in transformers>=5)
    * evaluation_strategy <-> eval_strategy
    """
    params = set(inspect.signature(cls.__init__).parameters)
    if "warmup_ratio" in kw and "warmup_ratio" not in params:
        ratio = kw.pop("warmup_ratio")
        if "warmup_steps" in params:
            kw["warmup_steps"] = ratio
    if "eval_strategy" in kw and "eval_strategy" not in params and "evaluation_strategy" in params:
        kw["evaluation_strategy"] = kw.pop("eval_strategy")
    dropped = [k for k in kw if k not in params]
    for k in dropped:
        kw.pop(k)
    if dropped:
        print(f"[hf_compat] ignored unsupported TrainingArguments: {dropped}")
    return cls(**kw)
