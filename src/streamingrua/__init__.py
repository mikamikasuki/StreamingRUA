"""StreamingRUA: control for robots that move while a model is still answering.

The law gives the set of requests one motion can still serve. The controller keeps
the most probable such set and leaves the widest margin for the report to come.
Paper: https://arxiv.org/abs/2612.37232
"""
from .box import Motion, construct, visible_action
from .components import ComponentStream
from .margin import Margin, choose_margin
from .plugin import Choice, filter_command
from .pulse import Pulse
from .stream import Decision, Stream

StreamingRUA = ComponentStream

__all__ = ["StreamingRUA", "Stream", "ComponentStream", "Decision", "Pulse", "construct",
           "visible_action", "Motion", "choose_margin", "Margin", "filter_command", "Choice"]
