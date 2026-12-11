"""Validated checkpoint loading for the floorplan model."""


def load_object_state_dict(model, state, *, legacy_strict=True):
    return model.load_state_dict(state, strict=legacy_strict)
