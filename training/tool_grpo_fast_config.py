"""CPU-only validation for the optional GRPO workload scheduler."""


def execution_options(config):
    if config is None:
        return None
    if not isinstance(config, dict):
        raise TypeError("execution must be an object")
    options = dict(config)
    if options.pop("engine", None) != "balanced":
        raise ValueError("unsupported GRPO execution engine")
    if set(options) - {"balance", "cache_memory_mib", "max_exchange_mib"}:
        raise ValueError("unknown balanced execution option")
    balance = options.setdefault("balance", True)
    if type(balance) is not bool:
        raise ValueError("balance must be bool")
    for key, default in [("cache_memory_mib", 2048), ("max_exchange_mib", 1024)]:
        value = options.setdefault(key, default)
        if type(value) is not int or not 1 <= value <= 4096:
            raise ValueError("invalid " + key)
    return options
