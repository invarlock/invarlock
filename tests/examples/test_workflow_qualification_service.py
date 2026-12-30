"""Local generation controls require locally measured inputs."""

import pytest

from examples.workflow_review import qualify
from tests.workflows.test_hosted_reporting import _review, _session


@pytest.mark.parametrize("baseline", ["synthetic", "vllm_offline", "hosted_chat"])
@pytest.mark.parametrize("finish", ["stop", "cancelled"])
def test_generation_controls_reject_service_observations(baseline, finish):
    profile, _ = _review(_session(finish), baseline=baseline)
    with pytest.raises(ValueError, match="generation controls require"):
        qualify.stages(profile)
