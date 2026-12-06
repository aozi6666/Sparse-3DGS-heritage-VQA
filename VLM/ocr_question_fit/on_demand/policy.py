"""The frozen adoption decision, with lazy callbacks. No labels or SRT."""
VALID = frozenset("ABCD")

def adopt(visual, has_evidence, visual_ocr, text_ocr, question_only):
    if not has_evidence:
        return visual, 'empty'
    proposed = visual_ocr()
    if proposed == visual or proposed not in VALID:
        return visual, 'visual_agree_or_invalid'
    if text_ocr() != proposed:
        return visual, 'text_disagrees'
    prior = question_only()
    if prior in VALID and prior != proposed:
        return proposed, 'adopt'
    return visual, 'no_text_change'
