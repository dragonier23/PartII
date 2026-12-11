import logging
from typing import Tuple

import torch
from torch import nn, Tensor
from datasets import Dataset
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from pos_tagging.base import BaseUnsupervisedClassifier


logger = logging.getLogger()


class NeuralHMMClassifier(BaseUnsupervisedClassifier):
    """Model 2: neural HMM following Tran et al. (2016)."""

    def __init__(
        self,
        num_states: int,
        num_obs: int,
        hidden_dim: int = 128,
        device: str = "cpu",
        batch_size: int = 256,
        num_inner_loop_updates: int = 6,
    ):
        self.num_states = num_states
        self.num_obs = num_obs
        self.hidden_dim = hidden_dim
        self.device = device
        self.batch_size = batch_size
        self.num_inner_loop_updates = num_inner_loop_updates
        # TODO(Model 2): define the neural parameterisations of the start,
        # transition, and emission distributions described by Tran et al. (2016),
        # then construct the optimiser. Implement only the base Section 4
        # model: do not add convolutional or LSTM layers.
        raise NotImplementedError

    @staticmethod
    def _log_normalize(log_matrix):
        return log_matrix - torch.logsumexp(log_matrix, dim=-1, keepdim=True)

    def collate_batch(self, batch):
        input_list = [
            torch.tensor(item["input_ids"], device=self.device) for item in batch
        ]
        lengths = torch.tensor(
            [len(item["input_ids"]) for item in batch],
            dtype=torch.int32,
            device=self.device,
        )

        padded_inputs = pad_sequence(input_list, batch_first=True, padding_value=0)

        return padded_inputs, lengths

    def get_probabilities(self) -> Tuple[Tensor, Tensor, Tensor]:
        # TODO(Model 2): return log-normalised start, transition, and emission
        # probabilities with shapes (N,), (N, N), and (N, M).
        raise NotImplementedError

    def train(
        self,
        inputs: Dataset,
        epochs: int = 5,
        method: str = "nhmm",
        continue_training=False,
    ) -> None:
        """
        Train a neural HMM.
        Reference: Unsupervised Neural Hidden Markov Models
        https://arxiv.org/pdf/1609.09007

        Args:
            inputs: dataset of observation sequences
            epochs: number of training epochs
            method: name of HMM method
            continue_training: whether to continue training from existing parameters
        """
        # TODO(Model 2): implement mini-batch maximum-likelihood training using
        # the log-space forward algorithm. Use `lengths` so padded positions do
        # not contribute to a sequence's likelihood.
        raise NotImplementedError

    def get_probabilities_for_eval(self):
        (
            self.start_probs_for_eval,
            self.transition_probs_for_eval,
            self.emission_probs_for_eval,
        ) = self.get_probabilities()
        self.start_probs_for_eval = self.start_probs_for_eval.cpu()
        self.transition_probs_for_eval = self.transition_probs_for_eval.cpu()
        self.emission_probs_for_eval = self.emission_probs_for_eval.cpu()

    def inference(self, input_ids) -> list:
        return self.viterbi_log(
            input_ids,
            self.start_probs_for_eval,
            self.transition_probs_for_eval,
            self.emission_probs_for_eval,
        )

    def viterbi_log(self, input_ids, start_probs, transition_probs, emission_probs):
        """Run Viterbi algorithm with log-scale probabilities"""
        # TODO(Model 2): implement log-space Viterbi decoding and backtracking.
        raise NotImplementedError


class ChiuRushNeuralHMMClassifier(NeuralHMMClassifier):
    """Model 3: basic neural HMM following Chiu and Rush (2020).

    The assignment uses only a small hidden-state set. The block
    parameterisation for scaling exact inference to very large state spaces is
    therefore intentionally outside this skeleton's requirements.
    """

    def __init__(
        self,
        num_states: int,
        num_obs: int,
        hidden_dim: int = 128,
        device: str = "cpu",
        batch_size: int = 256,
        num_inner_loop_updates: int = 6,
        dropout_rate: float = 0.5,
    ):
        # Do not call Model 2's constructor: Model 3 has its own neural
        # parameterisation.
        self.num_states = num_states
        self.num_obs = num_obs
        self.hidden_dim = hidden_dim
        self.device = device
        self.batch_size = batch_size
        self.num_inner_loop_updates = num_inner_loop_updates
        self.dropout_rate = dropout_rate

        # TODO(Model 3): define the Chiu--Rush neural parameterisation of the
        # start, transition, and emission distributions, including the model's
        # required state-dropout regularisation, then construct the optimiser.
        # Do not implement the optional block/large-state technique. State
        # dropout must be disabled when producing evaluation probabilities.
        raise NotImplementedError

    def get_probabilities(
        self, apply_state_dropout: bool = False
    ) -> Tuple[Tensor, Tensor, Tensor]:
        # TODO(Model 3): return log-normalised start, transition, and emission
        # probabilities with shapes (N,), (N, N), and (N, M). Apply the same
        # sampled state mask to the distributions only when
        # `apply_state_dropout` is true; evaluation calls this with false.
        raise NotImplementedError

    def train(
        self,
        inputs: Dataset,
        epochs: int = 5,
        method: str = "nhmm-chiu",
        continue_training=False,
    ) -> None:
        """Train the basic Chiu--Rush neural HMM."""
        # TODO(Model 3): implement mini-batch marginal-likelihood training
        # using exact log-space HMM inference and the required regularisation.
        # Use true sequence lengths to exclude padding from the likelihood.
        raise NotImplementedError

    def viterbi_log(self, input_ids, start_probs, transition_probs, emission_probs):
        """Decode with the Model 3 log-space HMM probabilities."""
        # TODO(Model 3): implement log-space Viterbi decoding and backtracking.
        raise NotImplementedError
