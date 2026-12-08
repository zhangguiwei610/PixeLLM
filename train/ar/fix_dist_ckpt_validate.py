# Checkpoint-save fix for torch 2.13 + ms-swift 4.4.2. ms-swift patches
# torch.distributed.checkpoint.default_planner._validate_global_plan to return True, but torch joins its return value as
# a list of errors ("; ".join(...)), so saving an mcore distributed checkpoint fails with
# "TypeError: can only join an iterable". The correct "no errors" value is an empty list. Loaded by ms-swift through
# --custom_register_path (train.py), i.e. after swift.megatron has been imported.


def apply():
    try:
        from torch.distributed.checkpoint import default_planner
    except Exception as e:
        print(f'[pixellm] dist-checkpoint validate fix not applied: {e}', flush=True)
        return False

    def _validate_global_plan(*args, **kwargs):
        return []  # no validation errors

    default_planner._validate_global_plan = _validate_global_plan
    print('[pixellm] dist-checkpoint validate fix applied', flush=True)
    return True


apply()
