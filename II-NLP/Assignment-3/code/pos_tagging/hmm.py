import logging
from typing import Callable, List, Tuple, Optional

import torch
from datasets import Dataset
from torch import Tensor
from tqdm import tqdm

from pos_tagging.base import BaseUnsupervisedClassifier

logger = logging.getLogger()


class HMMClassifier(BaseUnsupervisedClassifier):
    def __init__(
        self,
        num_states: int,
        num_obs: int,
        sEM_alpha: Optional[float],
        sEM_batch_size: Optional[int],
    ) -> None:
        """
        For N hidden states and M observations,
            transition_prob: (N+1) * (N+1), with [0, :] as initial probabilities
            emission_prob: N * M

        Args:
            num_states: number of hidden states
            num_obs: number of observations
        """
        self.num_states = num_states
        self.num_obs = num_obs
        # Initialized to epsilon, so allowing unseen transition/emission to have p > 0
        self.epsilon = 1e-5
        # Initialize transition and emission probabilities
        self.reset()
        self.sEM_alpha = sEM_alpha
        self.sEM_batch_size = sEM_batch_size

    def reset(self) -> None:
        """Reset the HMM parameters to initial state."""
        # transition_prob[0, :] is the start probabilities
        # transition_prob[1:, 1:] is the state transition probabilities
        self.transition_prob = torch.full(
            [self.num_states + 1, self.num_states + 1], self.epsilon
        )
        self.transition_prob[:, 0] = 0.0  # No transitions to the start state
        # emission_prob[i, j] = P(observation j | state i)
        self.emission_prob = torch.full([self.num_states, self.num_obs], self.epsilon)
        self.log_scale = False
        self.cnt = 0  # Number of updates in sEM

    def train(
        self,
        inputs: Dataset,
        epochs: int = 5,
        method: str = "mle",
        continue_training=False,
    ) -> None:
        with torch.no_grad():
            if method == "mle":
                self.train_logmle(inputs=inputs)
            elif method == "EM":
                self.train_EM_log(
                    inputs=inputs, num_iter=epochs, continue_training=continue_training
                )
            elif method == "sEM":
                assert (
                    self.sEM_alpha is not None
                ), "sEM_alpha must be provided for sEM training"
                assert (
                    self.sEM_batch_size is not None
                ), "sEM_batch_size must be provided for sEM training"
                self.train_sEM(
                    inputs=inputs,
                    num_iter=epochs,
                    eta_fn=lambda k: (k + 2) ** (-self.sEM_alpha),
                    batch_size=self.sEM_batch_size,
                    continue_training=continue_training,
                )
            elif method == "hardEM":
                self.train_EM_hard_log(
                    inputs=inputs, num_iter=epochs, continue_training=continue_training
                )
            else:
                raise ValueError("Invalid training method name")

    def inference(self, input_ids) -> list:
        return self.viterbi_log(input_ids)

    @staticmethod
    def _normalize(mat: Tensor) -> Tensor:
        for i in range(mat.size(0)):
            if torch.sum(mat[i]) == 0:
                continue
            mat[i] = mat[i] / torch.sum(mat[i])
        return mat

    @staticmethod
    def _log_normalize(log_matrix: Tensor) -> Tensor:
        return log_matrix - torch.logsumexp(log_matrix, dim=-1, keepdim=True)

    @staticmethod
    def _normalize_log(mat: Tensor) -> Tensor:
        for i in range(mat.size(0)):
            if torch.sum(mat[i]) == 0:
                continue
            mat[i] = torch.log(mat[i]) - torch.log(torch.sum(mat[i]))
        return mat

    def _normalize_probabilities(self) -> None:
        """Normalize the transition and emission probabilities."""
        self.transition_prob[:, 1:] -= torch.logsumexp(
            self.transition_prob[:, 1:], dim=1, keepdim=True
        )
        self.emission_prob -= torch.logsumexp(self.emission_prob, dim=1, keepdim=True)

    def baum_welch(
        self, inputs: List[str], initial_value: float
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Baum-Welch algorithm to compute expected counts

        Args:
            inputs: list of observation sequences
            initial_value: initial value for accumulators
        Returns:
            start_state_counts: log probabilities of starting in each state
            transition_counts: log probabilities of transitioning between states
            emission_counts: log probabilities of emitting each observation from each state
        """
        # TODO(Model 1): implement log-space forward/backward inference and
        # accumulate the expected start, transition, and emission counts.
        raise NotImplementedError

    def train_mle(self, inputs: Dataset) -> None:
        """Supervised training by MLE

        Args:
            inputs: dataset of observation sequences with corresponding hidden states
        """
        logger.info("Running MLE")
        assert not self.log_scale
        for sentence in tqdm(inputs, "MLE training", len(inputs)):
            # Tokens should have been tokenized
            input_ids = sentence["input_ids"]
            # UPoS or XPoS should have been mapped to integers
            tags = sentence["tags"]

            # Update initial probabilities
            self.transition_prob[0, tags[0] + 1] += 1

            for i in range(len(input_ids)):
                # Update transition probabilities
                if i < len(input_ids) - 1:
                    self.transition_prob[tags[i] + 1, tags[i + 1] + 1] += 1

                # Update emission probabilities
                self.emission_prob[tags[i], input_ids[i]] += 1

        self.transition_prob = self._normalize(self.transition_prob)
        self.emission_prob = self._normalize(self.emission_prob)

    def train_logmle(self, inputs: Dataset) -> None:
        """Train with MLE algorithm using log likelihood to avoid underflow

        Args:
            inputs: dataset of observation sequences with corresponding hidden states
        """
        logger.info("Running log-scale MLE")
        assert not self.log_scale
        for sentence in tqdm(inputs, "Log-MLE training", len(inputs)):
            # Tokens should have been tokenized
            input_ids = sentence["input_ids"]
            # UPoS or XPoS should have been mapped to integers
            tags = sentence["tags"]

            # Update initial probabilities
            self.transition_prob[0, tags[0] + 1] += 1

            for i in range(len(input_ids)):
                # Update transition probabilities
                if i < len(input_ids) - 1:
                    self.transition_prob[tags[i] + 1, tags[i + 1] + 1] += 1

                # Update emission probabilities
                self.emission_prob[tags[i], input_ids[i]] += 1

        self.transition_prob = self._normalize_log(self.transition_prob)
        self.emission_prob = self._normalize_log(self.emission_prob)
        self.log_scale = True

    def train_EM_log(
        self,
        inputs: Dataset,
        num_iter: int = 5,
        continue_training: bool = False,
    ) -> None:
        """
        Train an HMM with the standard EM algorithm.
        The expected counts are calculated by Baum-Welch.

        Args:
            inputs: dataset of observation sequences
            num_iter: number of EM iterations
            continue_training: whether to continue training from existing parameters
        """
        # TODO(Model 1): implement standard EM in log space.
        raise NotImplementedError

    def train_EM_hard_log(
        self,
        inputs: Dataset,
        num_iter: int = 10,
        continue_training: bool = False,
    ) -> None:
        """
        Train an HMM with the hard EM algorithm (also called Viterbi EM).

        Args:
            inputs: dataset of observation sequences
            num_iter: number of EM iterations
            continue_training: whether to continue training from existing parameters
        """
        # TODO(Model 1): implement hard/Viterbi EM in log space.
        raise NotImplementedError

    def train_sEM(
        self,
        inputs: Dataset,
        num_iter: int = 30,
        eta_fn: Callable[[int], float] = lambda k: 0.8,
        batch_size: int = 256,
        continue_training: bool = False,
    ) -> None:
        """
        Train an HMM with a stepwise EM algorithm.

        Args:
            inputs: dataset of observation sequences
            num_iter: number of EM iterations
            eta_fn: the function used to calculate the stepsize eta
            batch_size: mini-batch size for each step
            continue_training: whether to continue training from existing parameters
        """
        # TODO(Model 1): implement stepwise/online EM in log space.
        raise NotImplementedError

    def viterbi(self, input_ids):
        """Run Viterbi decoding with probability-space HMM parameters.

        Implement this function from scratch. The partial implementation in
        the previous skeleton was a buggy placeholder and has intentionally
        not been retained.
        """
        assert not self.log_scale
        # TODO(Model 1): implement Viterbi initialisation, recurrence, and
        # backtracking. Return one zero-based state id per observation.
        raise NotImplementedError

    def viterbi_log(self, input_ids):
        """Run Viterbi decoding with log-space HMM parameters.

        Implement this function from scratch. The partial implementation in
        the previous skeleton was a buggy placeholder and has intentionally
        not been retained.
        """
        assert self.log_scale
        # TODO(Model 1): implement log-space Viterbi initialisation,
        # recurrence, and backtracking. Return one zero-based state id per
        # observation.
        raise NotImplementedError
