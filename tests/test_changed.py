"""The selection rules of `pytest --changed` (tests/changed.py)."""
from tests.changed import select

IDS = [
    'tests/test_runtime.py::test_generated_kernels_match_torch[default-cpp]', 'tests/test_runtime.py::test_generated_kernels_match_torch[default-go]',
    'tests/test_runtime.py::test_generated_kernels_match_torch[default-zig]', 'tests/test_runtime.py::test_generated_kernels_match_torch[default-javame]',
    'tests/test_runtime.py::test_generated_kernels_match_torch[default-java]', 'tests/test_runtime.py::test_generated_kernels_match_torch[default-wasm]',
    'tests/test_runtime.py::test_exported_go_module_builds_and_generates_the_tokens_of_another_backend',
    'tests/test_configs.py::test_runtime_reproduces_the_shipped_config[v0id-nano-cpp]', 'tests/test_configs.py::test_config_loads_builds_and_runs[v0id-nano]',
    'tests/test_wasm.py::test_wasm_kernels_match_torch[default]', 'tests/test_java.py::test_java_se_export_builds_and_generates_the_tokens_of_another_backend',
    'tests/test_java.py::test_a_model_split_into_shard_processes_matches_torch[default]',
    'tests/test_text.py::test_encode_matches_the_tokenizers_library', 'tests/test_text_ports.py::test_go_text_layer_matches_the_reference',
    'tests/test_text_ports.py::test_javascript_text_layer_matches_the_reference', 'tests/test_text_ports.py::test_java_text_layer_matches_the_reference',
    'tests/test_nvfp4.py::test_qat_model_packs_losslessly_and_runs_on_cpu', 'tests/test_model.py::test_something',
]


def chosen(*paths):
    return set(select(paths, IDS))


def test_a_backend_change_runs_that_backend_only():
    assert chosen('primitives/go/gemm.go') == {i for i in IDS if '-go]' in i or '_go_' in i}
    cpp = chosen('primitives/cpp/gemm.hpp')
    assert 'tests/test_runtime.py::test_generated_kernels_match_torch[default-cpp]' in cpp and 'tests/test_nvfp4.py::test_qat_model_packs_losslessly_and_runs_on_cpu' in cpp
    assert not any('-go]' in i or '-zig]' in i for i in cpp)


def test_zig_serves_wasm_too_and_java_means_all_three_flavors():
    zig = chosen('primitives/zig/gemm.zig')
    assert any('-zig]' in i for i in zig) and any('-wasm]' in i for i in zig) and any('test_wasm.py' in i for i in zig)
    java = chosen('primitives/java/v0id/Moe.java')
    assert all(any(t in i for i in java) for t in ('-java]', '-javame]', 'shard_processes', 'test_java_text', 'test_java.py'))
    assert not any('-cpp]' in i for i in java)


def test_text_layer_ports_run_their_own_tests():
    assert chosen('text/go/v0text/sampler.go') == {'tests/test_text_ports.py::test_go_text_layer_matches_the_reference'}
    assert chosen('text/js/v0text.js') >= {'tests/test_text_ports.py::test_javascript_text_layer_matches_the_reference'}
    assert chosen('text/c/v0id_text.c') == {i for i in IDS if i.startswith(('tests/test_text.py', 'tests/test_text_ports.py'))}


def test_shared_code_runs_everything_and_docs_nothing():
    assert chosen('models/layers.py') == set(IDS) and chosen('dynamik/layout.py') == set(IDS) and chosen('chat.py') == set(IDS)
    assert chosen('README.md') == set() and chosen('docs/guide.md') == set()
    assert chosen('some/new/unknown/file.txt') == set(IDS)                       # a path no rule knows is not skipped


def test_a_changed_test_file_runs_itself_and_a_new_config_runs_the_config_tests():
    assert chosen('tests/test_model.py') == {'tests/test_model.py::test_something'}
    assert chosen('models/configs/v0id-pocket.yaml') == {i for i in IDS if i.startswith('tests/test_configs.py')}
    assert chosen('tests/test_runtime.py') == set(IDS)                           # the other files import its helpers
