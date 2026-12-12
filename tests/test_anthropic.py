import unittest

from modules.api.anthropic import convert_request


class ConvertRequestTest(unittest.TestCase):
    def test_thinking_mode_overrides_the_default_only_when_recognized(self):
        cases = [
            ('disabled', True, False),
            ('enabled', False, True),
            ('adaptive', False, True),
            (None, True, True),
            (None, False, False),
        ]
        for mode, default, expected in cases:
            with self.subTest(mode=mode, default=default):
                body = {'enable_thinking': default}
                if mode is not None:
                    body['thinking'] = {'type': mode}

                self.assertIs(convert_request(body)['enable_thinking'], expected)
