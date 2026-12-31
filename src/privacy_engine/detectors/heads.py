"""Channel contract for native Tagger ONNX exports. No value generation or policy."""

from ..taxonomy import CATEGORIES, ROLES
from .features import LINK

TAGS = len(CATEGORIES)
ROLES_N = len(ROLES)
EDGE = len(LINK)
HEADS = (TAGS, 1, ROLES_N, 1, EDGE)
TOTAL = sum(HEADS)
