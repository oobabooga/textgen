import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

with patch.object(sys, 'argv', sys.argv[:1]):
    from modules import chat


class ChatHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data_dir = patch.object(chat.shared, 'user_data_dir', Path(tmp.name))
        data_dir.start()
        self.addCleanup(data_dir.stop)
        self.state = {'mode': 'instruct', 'character_menu': 'None', 'search_chat': ''}

    def write_history(self, unique_id, content, mtime):
        path = chat.get_history_file_path(unique_id, self.state['character_menu'], self.state['mode'])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
        os.utime(path, (mtime, mtime))
        return path

    def test_listing_skips_bad_files_and_keeps_valid_histories(self):
        for mode in ('instruct', 'chat'):
            with self.subTest(mode=mode):
                self.state['mode'] = mode
                valid = {'internal': [['Hello', 'Hi']], 'visible': [['Hello', 'Hi']]}
                self.write_history('20261212-07-00-00', json.dumps(valid), 1)
                self.write_history('renamed chat', '{"data": [], "data_visible": []}', 2)
                malformed = self.write_history('20261212-07-01-00', '{not json', 3)
                self.write_history('20261212-07-02-00', '{"visible": [["Hello", "Hi"]]}', 4)
                self.write_history('20261212-07-03-00', '{"internal": [], "visible": [[]]}', 5)

                with self.assertLogs(chat.logger, level='WARNING') as logs:
                    histories = chat.find_all_histories_with_first_prompts(self.state)

                self.assertEqual(histories, [('renamed chat', 'renamed chat'), ('Hello', '20261212-07-00-00')])
                self.assertEqual(len(logs.records), 3)
                self.assertIn(str(malformed), logs.output[-1])
                self.assertEqual(malformed.read_text(encoding='utf-8'), '{not json')

    def test_latest_history_falls_back_when_last_visited_file_is_malformed(self):
        valid = {'internal': [['Hello', 'Hi']], 'visible': [['Hello', 'Hi']], 'metadata': {}}
        self.write_history('20261212-07-00-00', json.dumps(valid), 1)
        self.write_history('20261212-07-01-00', json.dumps(valid), 2)
        malformed = self.write_history('20261212-06-00-00', '{not json', 0)
        chat.save_last_chat_state('None', 'instruct', malformed.stem)

        with self.assertLogs(chat.logger, level='WARNING') as logs:
            history, unique_id = chat.load_latest_history(self.state)

        self.assertEqual((history, unique_id), (valid, '20261212-07-01-00'))
        self.assertIn(str(malformed), logs.output[0])
