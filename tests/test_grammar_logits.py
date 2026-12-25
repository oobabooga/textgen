import unittest
from unittest.mock import Mock

import torch

from modules.grammar.logits_process import GrammarConstrainedLogitsProcessor


class TestGrammarConstrainedLogitsProcessor(unittest.TestCase):
    def test_grammar_mask_matches_model_vocabulary(self):
        grammar = Mock()
        grammar.batch_filter_vocab.return_value = torch.tensor([[True, False, True], [False, True, False]])
        input_ids = torch.tensor([[0], [1]])
        scores = torch.tensor([[1., 2., 3., 100.], [4., 5., 6., 100.]])
        expected = torch.tensor([[1., -torch.inf, 3., -torch.inf], [-torch.inf, 5., -torch.inf, -torch.inf]])

        for vocab_size in (2, 3, 4):
            with self.subTest(vocab_size=vocab_size):
                processor = GrammarConstrainedLogitsProcessor(grammar)
                result = processor(input_ids, scores[:, :vocab_size].clone())
                torch.testing.assert_close(result, expected[:, :vocab_size])
