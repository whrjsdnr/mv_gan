"""정규화 기본값과 기존 리뷰 보존 규칙을 확인합니다."""
import pytest
import torch

from hcgan.spatial.scn.stage1 import Stage1MVSCN
from hcgan.spatial.scn.stage1_review import review_all


def test_dropout_legacy_weights():
    """dropout은 가중치를 추가하지 않아 옛 checkpoint를 그대로 읽습니다."""
    old = Stage1MVSCN()
    new = Stage1MVSCN(dropout=0.1)
    new.load_state_dict(old.state_dict(), strict=True)
    new.eval()
    assert not new.dropout.training
    with pytest.raises(ValueError):
        Stage1MVSCN(dropout=1)


def test_skip_preserves_existing(tmp_path, monkeypatch):
    """이미 있는 결과는 평가 함수를 부르거나 내용을 바꾸지 않습니다."""
    import hcgan.spatial.scn.stage1_review as module
    run = tmp_path / 'run'
    run.mkdir()
    torch.save({}, run / 'checkpoint_000001.pt')
    output = tmp_path / 'review'
    target = output / 'checkpoint_000001'
    target.mkdir(parents=True)
    marker = target / 'keep.txt'
    marker.write_text('original')
    monkeypatch.setattr(module, 'evaluate_checkpoint', lambda *a, **k: pytest.fail('overwrite'))
    assert review_all(output, True, run) == []
    assert marker.read_text() == 'original'
