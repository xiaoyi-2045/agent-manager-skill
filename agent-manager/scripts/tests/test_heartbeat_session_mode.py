from __future__ import annotations
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import main  # noqa: E402


class HeartbeatSessionModeTests(unittest.TestCase):
    def setUp(self):
        self.temp_root = Path(tempfile.mkdtemp(prefix='heartbeat-mode-'))

    def tearDown(self):
        shutil.rmtree(self.temp_root, ignore_errors=True)

    def test_normalize_heartbeat_session_mode(self):
        self.assertEqual(main._normalize_heartbeat_session_mode('auto'), 'auto')
        self.assertEqual(main._normalize_heartbeat_session_mode('fresh'), 'fresh')
        self.assertEqual(main._normalize_heartbeat_session_mode('force'), 'force')
        self.assertEqual(main._normalize_heartbeat_session_mode('restore'), 'restore')
        self.assertEqual(main._normalize_heartbeat_session_mode('AUTO'), 'auto')
        self.assertEqual(main._normalize_heartbeat_session_mode('unknown'), 'restore')
        self.assertEqual(main._normalize_heartbeat_session_mode(None), 'restore')

    def test_normalize_heartbeat_mode(self):
        self.assertEqual(main._normalize_heartbeat_mode('full_speed'), 'full_speed')
        self.assertEqual(main._normalize_heartbeat_mode('FULL_SPEED'), 'full_speed')
        self.assertEqual(main._normalize_heartbeat_mode('normal'), 'normal')
        self.assertEqual(main._normalize_heartbeat_mode('unknown'), 'normal')
        self.assertEqual(main._normalize_heartbeat_mode(None), 'normal')

    def test_extract_context_left_percent_prefers_latest_match(self):
        output = (
            '... 43% context left\n'
            '... some more text\n'
            '... 18% context left\n'
        )
        self.assertEqual(main._extract_context_left_percent(output, launcher='codex'), 18)

    def test_extract_context_left_percent_handles_missing_values(self):
        self.assertIsNone(main._extract_context_left_percent('no context marker here', launcher='codex'))
        self.assertIsNone(main._extract_context_left_percent('999% context left', launcher='codex'))

    def test_extract_context_left_percent_respects_provider_patterns(self):
        output = '18% context left'
        self.assertEqual(main._extract_context_left_percent(output, launcher='codex'), 18)
        self.assertEqual(main._extract_context_left_percent(output, launcher='unknown-cli'), 18)

    def test_extract_llama_server_context_usage(self):
        output = (
            'slot update_slots: id  0 | task 138 | new prompt, '
            'n_ctx_slot = 65536, n_keep = 0, task.n_tokens = 49152\n'
        )
        usage = main._extract_llama_server_context_usage(output, reserve_tokens=4096)
        self.assertIsNotNone(usage)
        self.assertEqual(usage['context_size'], 65536)
        self.assertEqual(usage['prompt_tokens'], 49152)
        self.assertEqual(usage['reserve_tokens'], 4096)
        self.assertEqual(usage['context_left_percent'], 18)

    def test_extract_llama_server_context_usage_uses_latest_prompt(self):
        output = (
            'slot update_slots: id  0 | task 1 | new prompt, '
            'n_ctx_slot = 65536, n_keep = 0, task.n_tokens = 20000\n'
            'slot update_slots: id  0 | task 2 | new prompt, '
            'n_ctx_slot = 65536, n_keep = 0, task.n_tokens = 50000\n'
        )
        usage = main._extract_llama_server_context_usage(output, reserve_tokens=4096)
        self.assertIsNotNone(usage)
        self.assertEqual(usage['prompt_tokens'], 50000)
        self.assertLess(usage['context_left_percent'], main._HEARTBEAT_AUTO_CONTEXT_THRESHOLD)

    def test_extract_llama_server_context_usage_detects_context_error(self):
        output = 'API Error: 400 request exceeds available context size'
        usage = main._extract_llama_server_context_usage(output, fallback_ctx_size=65536)
        self.assertIsNotNone(usage)
        self.assertEqual(usage['context_size'], 65536)
        self.assertEqual(usage['context_left_percent'], 0)
        self.assertEqual(usage['reason'], 'context_limit_error')

    def test_detect_context_guard_left_percent_from_tmux_output(self):
        output = (
            'slot update_slots: id  0 | task 138 | new prompt, '
            'n_ctx_slot = 65536, n_keep = 0, task.n_tokens = 49152\n'
        )
        context_guard = {
            'enabled': True,
            'source': 'llama_server_tmux',
            'tmux_target': 'llama-server',
            'ctx_size': 65536,
            'reserve_tokens': 4096,
        }
        with patch('main._capture_context_guard_output', return_value=output):
            self.assertEqual(main._detect_context_guard_left_percent(context_guard), 18)

    def test_detect_context_guard_left_percent_ignores_disabled_or_unknown_source(self):
        with patch('main._capture_context_guard_output') as mock_capture:
            self.assertIsNone(main._detect_context_guard_left_percent({'enabled': False}))
            self.assertIsNone(main._detect_context_guard_left_percent({'source': 'unsupported'}))
        mock_capture.assert_not_called()

    def test_detect_agent_context_left_percent_falls_back_to_context_guard(self):
        with patch('main.capture_output', return_value='no visible context marker'), \
                patch('main._detect_context_guard_left_percent', return_value=12):
            self.assertEqual(
                main._detect_agent_context_left_percent(
                    'emp-0001',
                    launcher='codex',
                    context_guard={'enabled': True},
                ),
                12,
            )

    def test_detect_agent_context_left_percent_prefers_tui_output(self):
        with patch('main.capture_output', return_value='73% context left'), \
                patch('main._detect_context_guard_left_percent') as mock_guard:
            self.assertEqual(
                main._detect_agent_context_left_percent(
                    'emp-0001',
                    launcher='codex',
                    context_guard={'enabled': True},
                ),
                73,
            )
        mock_guard.assert_not_called()

    def test_heartbeat_handoff_saved_detection(self):
        temp_root = Path(tempfile.mkdtemp(prefix='hb-handoff-'))
        try:
            handoff_file = temp_root / 'handoff.md'
            handoff_file.write_text('- Status: pending\n', encoding='utf-8')
            self.assertFalse(main._heartbeat_handoff_saved(handoff_file))

            handoff_file.write_text('- Status: saved\n## Next Action\n- run', encoding='utf-8')
            self.assertTrue(main._heartbeat_handoff_saved(handoff_file))

            handoff_file.write_text('\n'.join(['line'] * 40), encoding='utf-8')
            self.assertTrue(main._heartbeat_handoff_saved(handoff_file))
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)

    def test_should_rollover_heartbeat_session(self):
        self.assertTrue(main._should_rollover_heartbeat_session('fresh', None))
        self.assertTrue(main._should_rollover_heartbeat_session('auto', 24))
        self.assertFalse(main._should_rollover_heartbeat_session('auto', 25))
        self.assertFalse(main._should_rollover_heartbeat_session('auto', None))
        self.assertFalse(main._should_rollover_heartbeat_session('restore', 1))

    def test_sync_codex_fullspeed_stop_hook_writes_managed_hook(self):
        workspace = self.temp_root / 'workspace'
        codex_dir = workspace / '.codex'
        codex_dir.mkdir(parents=True, exist_ok=True)
        (workspace / '.git').mkdir()
        hooks_payload = {
            'hooks': {
                'Stop': [
                    {
                        'hooks': [
                            {
                                'type': 'command',
                                'command': 'python3 /tmp/fullspeed_stop_hook.py --agent EMP_0001',
                                'statusMessage': main._FULL_SPEED_STOP_HOOK_STATUS_MESSAGE,
                            },
                            {
                                'type': 'command',
                                'command': 'python3 /tmp/custom.py',
                                'statusMessage': 'custom stop hook',
                            },
                        ]
                    }
                ]
            }
        }
        hooks_path = codex_dir / 'hooks.json'
        hooks_path.write_text(__import__('json').dumps(hooks_payload, ensure_ascii=False, indent=2) + "\n", encoding='utf-8')
        agent_config = {
            'name': 'dev',
            'file_id': 'EMP_0001',
            'working_directory': str(workspace),
            'launcher': 'codex',
            'heartbeat': {
                'enabled': True,
                'mode': 'full_speed',
                'max_runtime': '5m',
            },
        }

        with patch('main.get_repo_root', return_value=self.temp_root):
            result = main._sync_codex_fullspeed_stop_hook(agent_config, working_dir=str(workspace), repo_root=self.temp_root)

        self.assertTrue(result['enabled'])
        self.assertTrue(hooks_path.exists())
        self.assertFalse(result['active'])

        payload = __import__('json').loads(hooks_path.read_text(encoding='utf-8'))
        stop_groups = payload['hooks']['Stop']
        self.assertEqual(len(stop_groups), 1)
        self.assertEqual(stop_groups[0]['hooks'][0]['statusMessage'], 'custom stop hook')

    def test_sync_codex_fullspeed_stop_hook_keeps_managed_hook_when_mode_normal(self):
        workspace = self.temp_root / 'workspace'
        codex_dir = workspace / '.codex'
        codex_dir.mkdir(parents=True, exist_ok=True)
        (workspace / '.git').mkdir()
        managed_command = 'python3 /tmp/fullspeed_stop_hook.py --agent EMP_0001'
        hooks_payload = {
            'hooks': {
                'Stop': [
                    {
                        'hooks': [
                            {
                                'type': 'command',
                                'command': managed_command,
                                'statusMessage': main._FULL_SPEED_STOP_HOOK_STATUS_MESSAGE,
                            },
                            {
                                'type': 'command',
                                'command': 'python3 /tmp/custom.py',
                                'statusMessage': 'custom stop hook',
                            },
                        ]
                    }
                ]
            }
        }
        hooks_path = codex_dir / 'hooks.json'
        hooks_path.write_text(__import__('json').dumps(hooks_payload, ensure_ascii=False, indent=2) + "\n", encoding='utf-8')
        agent_config = {
            'name': 'dev',
            'file_id': 'EMP_0001',
            'working_directory': str(workspace),
            'launcher': 'codex',
            'heartbeat': {
                'enabled': True,
                'mode': 'normal',
            },
        }

        with patch('main.get_repo_root', return_value=self.temp_root):
            result = main._sync_codex_fullspeed_stop_hook(agent_config, working_dir=str(workspace), repo_root=self.temp_root)

        self.assertTrue(result['enabled'])
        self.assertFalse(result['active'])
        payload = __import__('json').loads(hooks_path.read_text(encoding='utf-8'))
        stop_groups = payload['hooks']['Stop']
        self.assertEqual(len(stop_groups), 1)
        self.assertEqual(stop_groups[0]['hooks'][0]['statusMessage'], 'custom stop hook')


if __name__ == '__main__':
    unittest.main()
