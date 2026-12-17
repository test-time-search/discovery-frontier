def strip_param_name_prefix(name: str):
    prefix = "module."
    while name.startswith(prefix):
        name = name.removeprefix(prefix)
    return name


def resolve_use_gloo_process_groups(args):
    """Read the Gloo process-group flag across Megatron argument versions."""
    if hasattr(args, "use_gloo_process_groups"):
        return args.use_gloo_process_groups
    if hasattr(args, "enable_gloo_process_groups"):
        return args.enable_gloo_process_groups
    raise AttributeError(
        "Megatron arguments define neither use_gloo_process_groups nor "
        "enable_gloo_process_groups"
    )
