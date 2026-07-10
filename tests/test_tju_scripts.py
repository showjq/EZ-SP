from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[3]


def test_tju_training_script_skips_ddp_test_by_default():
    script = (WORKSPACE / "scripts" / "11_train_tju_dpcss_rgbixyz.sh").read_text()

    assert "TJUDPCSS_PARTITION_TEST=${TJUDPCSS_PARTITION_TEST:-false}" in script
    assert "TJUDPCSS_SEMANTIC_TEST=${TJUDPCSS_SEMANTIC_TEST:-false}" in script
    assert 'test="$TJUDPCSS_PARTITION_TEST"' in script
    assert 'test="$TJUDPCSS_SEMANTIC_TEST"' in script


def test_tju_from_scratch_script_has_safe_defaults_and_clear_progress():
    script = (
        WORKSPACE / "scripts" / "24_train_tju_dpcss_rgbixyz_from_scratch.sh"
    ).read_text()

    assert "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}" in script
    assert "TJUDPCSS_NUM_WORKERS=${TJUDPCSS_NUM_WORKERS:-4}" in script
    assert "TJUDPCSS_PARTITION_BATCH_SIZE=${TJUDPCSS_PARTITION_BATCH_SIZE:-4}" in script
    assert "TJUDPCSS_SEMANTIC_BATCH_SIZE=${TJUDPCSS_SEMANTIC_BATCH_SIZE:-4}" in script
    assert "PARTITION_EXPERIMENT=${PARTITION_EXPERIMENT:-partition/tju_dpcss_rgbixyz_ezsp_2gpu}" in script
    assert "SEMANTIC_EXPERIMENT=${SEMANTIC_EXPERIMENT:-semantic/tju_dpcss_rgbixyz_ezsp_2gpu}" in script
    assert "[STEP 1/5]" in script
    assert "[STEP 5/5]" in script
    assert "datamodule.pretrained_cnn_ckpt_path=\"$PARTITION_CKPT\"" in script
    assert "tee \"$PARTITION_LOG\"" in script
    assert "tee \"$SEMANTIC_LOG\"" in script
