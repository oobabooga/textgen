import unittest
from datetime import datetime
from unittest.mock import patch
from uuid import UUID

from modules.chat_history_ids import generate_history_id, is_timestamp_history_id


class ChatHistoryIdTests(unittest.TestCase):
    def test_ids_are_distinct_when_generated_in_the_same_second(self):
        fixed_now = datetime(2026, 12, 5, 18, 0, 0)
        with patch('modules.chat_history_ids.datetime') as clock:
            clock.now.return_value = fixed_now
            with patch('modules.chat_history_ids.uuid4', side_effect=[UUID(int=1), UUID(int=2)]):
                first = generate_history_id()
                second = generate_history_id()

        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith('20261205-18-00-00-'))
        self.assertTrue(second.startswith('20261205-18-00-00-'))
        self.assertTrue(is_timestamp_history_id(first))
        self.assertTrue(is_timestamp_history_id(second))

    def test_timestamp_id_detection_accepts_legacy_and_unique_ids(self):
        self.assertTrue(is_timestamp_history_id('20261205-18-00-00'))
        self.assertTrue(is_timestamp_history_id('20261205-18-00-00-' + 'a' * 32))
        self.assertFalse(is_timestamp_history_id('incognito-20261205-18-00-00'))
        self.assertFalse(is_timestamp_history_id('named-chat'))


if __name__ == '__main__':
    unittest.main()
