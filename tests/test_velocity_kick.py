import numpy as np
import pytest

from utils import velocity_kick


def test_velocity_kick_adds_delta_v_and_preserves_angular_velocity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {}
    linear_velocity = (1.0, -0.5, 0.25)
    angular_velocity = (0.1, 0.2, -0.3)

    monkeypatch.setattr(
        velocity_kick.p,
        "getBaseVelocity",
        lambda body_id, **kwargs: (linear_velocity, angular_velocity),
    )
    monkeypatch.setattr(
        velocity_kick.p,
        "resetBaseVelocity",
        lambda body_id, **kwargs: calls.update(body_id=body_id, **kwargs),
    )

    velocity_kick.apply_velocity_kick(7, 42, np.array([0.0, 2.0, 0.0]))

    assert calls["body_id"] == 42
    assert calls["physicsClientId"] == 7
    assert calls["linearVelocity"] == [1.0, 1.5, 0.25]
    assert calls["angularVelocity"] == angular_velocity
