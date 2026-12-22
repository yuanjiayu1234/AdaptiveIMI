from unittest.mock import patch
from types import SimpleNamespace
import pytest
from adaptive_imi.kernels import native


def test_toolkit_mismatch_reports_paths(tmp_path):
    (tmp_path / 'include').mkdir()
    (tmp_path / 'include/cuda.h').write_text('#define CUDA_VERSION 13000\n')
    with patch('subprocess.run', return_value=SimpleNamespace(stdout='Cuda compilation tools, release 12.4, V12.4.1')):
        with pytest.raises(RuntimeError, match='CUDA_HOME') as exc:
            native.check_toolkit(tmp_path)
    assert str(tmp_path / 'bin/nvcc') in str(exc.value)
    assert str(tmp_path / 'include/cuda.h') in str(exc.value)


def test_toolkit_matching_versions(tmp_path):
    (tmp_path / 'include').mkdir()
    (tmp_path / 'include/cuda.h').write_text('#define CUDA_VERSION 12040\n')
    with patch('subprocess.run', return_value=SimpleNamespace(stdout='release 12.4, V12.4.1')):
        native.check_toolkit(tmp_path)


def test_toolkit_uses_torch_nvcc_override_without_shell(tmp_path):
    (tmp_path/'include').mkdir()
    (tmp_path/'include/cuda.h').write_text('#define CUDA_VERSION 12040\n')
    with patch('subprocess.run',return_value=SimpleNamespace(stdout='release 12.4')) as run:
        native.check_toolkit(tmp_path,'ccache /opt/toolkit/bin/nvcc')
    assert run.call_args.args[0]==['ccache','/opt/toolkit/bin/nvcc','--version']
