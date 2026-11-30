"""통합 검증은 Mock과 기존 실제 모델 연결 결과를 서로 다른 파일에 기록합니다."""

from dataclasses import asdict

from hcgan.adapters.generator import generator_adapter, preview
from hcgan.adapters.spatial_provider import spatial_provider
from hcgan.common import dump


def smoke(
    provider="mock",
    generator="mock",
    checkpoint=None,
    run="artifacts/team/integration",
    **provider_args,
):
    """두 모드를 명시적으로 전달해야 하며 real 미구현을 감추지 않습니다."""
    inputs = spatial_provider(provider, **provider_args).build()
    outputs = generator_adapter(generator, checkpoint).generate(inputs)
    # 실제 모델 연결 시험은 결과 Tensor 검증만 수행합니다. 합성 데이터셋을 만들지 않습니다.
    image = preview(inputs, outputs, path=f"{run}/five_views.png") if generator == "mock" else None
    result = {
        "status": "VERIFIED_CONNECTION_ONLY",
        "provider": provider,
        "generator": generator,
        "geometry": inputs.shared_conditions[0].geometry_status,
        "manifest_hash": inputs.manifest_hash,
        "checkpoint_hash": outputs.checkpoint_hash,
        "synthetic_product_id": outputs.synthetic_product_id,
        "source_product_id": outputs.source_product_id,
        "preview": image,
        "is_final_real_integration": provider == "real" and generator == "real",
    }
    dump(f"{run}/result.json", result)
    return result


def export_conditions(inputs, path="artifacts/team/spatial_conditions.json"):
    """이미지는 제외하고 수치 마스크/히트맵/좌표/버전/출처를 JSON으로 전달합니다."""
    inputs.validate()

    def convert(value):
        if hasattr(value, "tolist"):
            return convert(value.tolist())
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [convert(x) for x in value]
        import math

        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    payload = {
        "contract_version": inputs.shared_conditions[0].condition_version,
        "provider_mode": inputs.provider_mode,
        "products": [asdict(p) for p in inputs.products],
        "shared_conditions": [asdict(c) for c in inputs.shared_conditions],
        "view_conditions": [[asdict(v) for v in batch] for batch in inputs.view_conditions],
        "shared_latent": inputs.shared_latent,
        "view_ids": inputs.view_ids,
        "visibility": inputs.visibility,
        "visibility_valid": inputs.visibility_valid,
        "manifest_hash": inputs.manifest_hash,
    }
    dump(path, convert(payload))
    return {
        "path": path,
        "provider_mode": inputs.provider_mode,
        "status": "EXPORTED_CONDITIONS_NOT_IMAGES",
    }
