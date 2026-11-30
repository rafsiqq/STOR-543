# builtin

# external

# internal


def opponent_options(mode: str | None, options: dict | None) -> dict:
    settings = dict(options or {})
    if mode is None:
        return settings
    if mode not in ("self_play", "tactical"):
        raise ValueError("opponent must be 'self_play' or 'tactical'")
    if mode == "self_play":
        if settings:
            raise ValueError("self_play does not accept opponent_kwargs")
        return {}
    if settings.keys() - {"mistake_rate"}:
        raise ValueError("tactical opponent_kwargs accepts only mistake_rate")
    return {
        "type": "tactical", "mistake_rate": 0.0, **settings,
        "rate": 1.0, "move_share": 1.0, "share_floor": 1.0,
    }
