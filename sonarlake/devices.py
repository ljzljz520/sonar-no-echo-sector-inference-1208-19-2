"""Sonar device profiles and no-echo (lost-return) encodings.

The same raw number can mean different things on different heads:
the Mk2 head writes -10.0 as its no-echo sentinel, while the legacy head uses
an offset depth datum whose *real* shallow-water readings include -10.0.
Eligibility can therefore never be decided from the numeric value alone; the
device profile and the field calibration record decide it.
"""

from __future__ import annotations

import json
import os

DEFAULT_PROFILES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "calibration", "device_profiles.json",
)


class DeviceProfile:
    def __init__(self, data):
        self.device_id = data["device_id"]
        self.no_echo_value = float(data["no_echo_value"])
        self.valid_min = float(data["valid_depth_range_m"][0])
        self.valid_max = float(data["valid_depth_range_m"][1])
        self.datum_note = data.get("datum_note", "")

    def is_no_echo(self, raw_depth: float) -> bool:
        return float(raw_depth) == self.no_echo_value

    def is_valid_depth(self, raw_depth: float) -> bool:
        v = float(raw_depth)
        if v == self.no_echo_value:
            return False
        return self.valid_min <= v <= self.valid_max


class DeviceRegistry:
    def __init__(self, profiles):
        self._profiles = {p.device_id: p for p in profiles}

    @classmethod
    def load(cls, path=DEFAULT_PROFILES_PATH):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls([DeviceProfile(d) for d in data["devices"]])

    def get(self, device_id: str) -> DeviceProfile:
        return self._profiles[device_id]

    def is_no_echo(self, device_id: str, raw_depth: float) -> bool:
        return self.get(device_id).is_no_echo(raw_depth)

    def is_valid_depth(self, device_id: str, raw_depth: float) -> bool:
        return self.get(device_id).is_valid_depth(raw_depth)
