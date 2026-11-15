"""Ensure ttnn.set_fabric_config defaults to RELAXED_INIT when enabling fabric so 1-channel-per-hop
FABRIC_1D_RING is not rejected if a redundant 2nd QSFP-DD lane is untrained."""
import sys

class _TtnnFabricHook:
    def find_spec(self, fullname, path, target=None):
        return None

try:
    import ttnn
    _orig_set_fabric = ttnn.set_fabric_config
    def _relaxed_set_fabric(fabric_config, reliability_mode=None, *args, **kwargs):
        if fabric_config != ttnn.FabricConfig.DISABLED and reliability_mode is None:
            reliability_mode = ttnn.FabricReliabilityMode.RELAXED_INIT
        if reliability_mode is not None:
            return _orig_set_fabric(fabric_config, reliability_mode, *args, **kwargs)
        return _orig_set_fabric(fabric_config, *args, **kwargs)
    ttnn.set_fabric_config = _relaxed_set_fabric
except Exception:
    pass
