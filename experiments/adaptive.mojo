"""Draft budget for a single Qwen MTP head. Two bits per verified pass."""


@export("lab_draft_limit")
def draft_limit(history: Int32, full: Int32, maximum: Int32) abi("C") -> Int32:
    # Start with 3 on a compact head. At most 2 on an expensive full head.
    # Two weak passes shrink the window. Successful short drafts reopen it.
    var recent = (history & 3) + ((history >> 2) & 3)
    var depth = Int32(3) if recent >= 3 else Int32(2)
    if recent == 0 or (full != 0 and recent < 2):
        depth = 1
    elif full != 0:
        depth = 2
    return min(depth, maximum)
