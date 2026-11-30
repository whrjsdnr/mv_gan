"""개발자 A 출력은 공통 계약 검증기를 통과해야 합니다."""


def validate_conditions(conditions):
    """가시성·좌표·ROI·히트맵 Shape를 한 시점씩 검사합니다."""
    for condition in conditions:
        condition.validate()
    return True
