"""공통 분류표 검증: 숫자 범위뿐 아니라 품목과 불량 ID의 의미도 확인합니다."""

import json
from pathlib import Path


def validate_taxonomy(inputs, mapping=None):
    """기존 111 불량 + 30 정상 클래스를 수정하지 않고 category/id 조합을 검사합니다."""
    from .types import ContractError

    if mapping is None:
        path = Path(__file__).resolve().parents[3] / "manifests/taxonomy.json"
        mapping = json.loads(path.read_text())["name_to_id"]
    if len(mapping) != 141 or set(mapping.values()) != set(range(141)):
        raise ContractError("141개 원본 클래스 정의가 변했습니다.")
    categories = sorted({name.split("/")[0] for name in mapping})
    for p, c in zip(inputs.products, inputs.shared_conditions):
        if categories[p.category_id] != p.category_name:
            raise ContractError("Category ID와 품목 이름이 일치하지 않습니다.")
        if c.defect_class_id is not None:
            name = next(k for k, v in mapping.items() if v == c.defect_class_id)
            if not name.startswith(p.category_name + "/") or name.endswith("/OK"):
                raise ContractError("품목에 맞지 않는 불량 class ID입니다.")
    return True
