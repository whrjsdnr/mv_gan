"""원본 주석 상태와 실제 마스크를 가시성 관측으로 바꾸는 작은 기준 함수입니다."""


def observed_visibility(annotation_status, mask=None):
    """마스크 누락은 UNKNOWN이며 정상 데이터로 자동 변환하지 않습니다."""
    if annotation_status == "KNOWN_NORMAL":
        return "NOT_VISIBLE"
    if annotation_status == "KNOWN_MASK" and mask is not None:
        return "VISIBLE" if mask.any() else "NOT_VISIBLE"
    return "UNKNOWN"
