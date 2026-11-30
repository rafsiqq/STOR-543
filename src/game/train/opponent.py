# builtin

# external

# internal


DEFAULT_TACTICAL_SCHEDULE = {
    "mistake_rate": 0.8, "mistake_rate_final": 0.0, "mistake_rate_episodes": 2500,
}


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
    if settings.keys() - DEFAULT_TACTICAL_SCHEDULE.keys():
        raise ValueError("tactical opponent_kwargs accepts only mistake_rate, mistake_rate_final, mistake_rate_episodes")
    defaults = {} if settings.keys() == {"mistake_rate"} else DEFAULT_TACTICAL_SCHEDULE
    return {
        "type": "tactical", **defaults, **settings,
        "rate": 1.0, "move_share": 1.0, "share_floor": 1.0,
    }
