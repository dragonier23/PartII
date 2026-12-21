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
        N = self.num_states
        M = self.num_obs
        A = self.transition_prob[1:, 1:]

        start_state_counts = torch.full((N,), initial_value, dtype=torch.float64)
        transition_counts = torch.full((N, N), initial_value, dtype=torch.float64)
        emission_counts = torch.full((N, M), initial_value, dtype=torch.float64)

        for input_ids in inputs: 
            a = self.forward_baum_welch(input_ids)
            b = self.backward_baum_welch(input_ids)
            log_prob_sentence = torch.logsumexp(a[-1], dim=0)

            g = torch.exp(a + b - log_prob_sentence)

            for t in range(len(input_ids) - 1): 
                s = a[t][:, None] + A + (b[t+1] + self.emission_prob[:, input_ids[t+1]])[None, :] - log_prob_sentence
                transition_counts += torch.exp(s)

            start_state_counts += g[0]
            obs = torch.tensor(input_ids, dtype=torch.long)
            emission_counts.index_add_(1, obs, g.T.double())

        return start_state_counts.log(), transition_counts.log(), emission_counts.log()

    def forward_baum_welch(self, input_ids: List[int]) -> Tensor: 
        a = [] 
        
        start_probs = self.transition_prob[0, 1:]
        A = self.transition_prob[1:, 1:]
        a.append(start_probs + self.emission_prob[:, input_ids[0]])

        for obs in input_ids[1:]: 
            probs = a[-1][:, None] + A 
            tmp = torch.logsumexp(probs, dim=0)
            a.append(tmp + self.emission_prob[:, obs]) 
        return torch.stack(a)

    def backward_baum_welch(self, input_ids: List[int]) -> Tensor: 
        b = [torch.zeros(self.num_states)]

        A = self.transition_prob[1:, 1:]

        for obs in input_ids[:0:-1]:
            probs = b[-1] + A + self.emission_prob[:, obs]
            b.append(torch.logsumexp(probs, dim=1))

        return torch.stack(b[::-1])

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

    def random_init_log(self): 
        self.reset() 
        self.log_scale = True 
        self.transition_prob = torch.rand_like(self.transition_prob).log()
        self.transition_prob[:, 0] = float('-inf')
        self.emission_prob = torch.rand_like(self.emission_prob).log()
        self._normalize_probabilities()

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
        if not continue_training: 
            self.random_init_log()
        assert self.log_scale

        logger.info("Running EM log")
        sentences = list(inputs["input_ids"])
        for i in tqdm(range(num_iter), "EM log training"):
            start_probs, transition_probs, emission_probs = self.baum_welch(sentences, self.epsilon)
            self.transition_prob[0, 1:] = start_probs
            self.transition_prob[1:, 1:] = transition_probs
            self.emission_prob[:] = emission_probs
            self._normalize_probabilities()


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
        if not continue_training: 
            self.random_init_log()
        assert self.log_scale

        logger.info("Running Hard EM log")
        N, M = self.num_states, self.num_obs
        one = torch.tensor(1.0, dtype=torch.float64)

        sentences = list(inputs["input_ids"])
        for i in tqdm(range(num_iter), "EM log training"):
            start_count = torch.zeros(N, dtype=torch.float64)
            transition_counts = torch.zeros((N, N), dtype=torch.float64)
            emission_counts = torch.zeros((N, M), dtype=torch.float64)

            for sentence in sentences:
                best = torch.tensor(self.viterbi_log(sentence))
                obs = torch.tensor(sentence)
                start_count[best[0]] += 1
                transition_counts.index_put_((best[:-1], best[1:]), one, accumulate=True)
                emission_counts.index_put_((best, obs), one, accumulate=True)        
        
            self.transition_prob[0, 1:] = (start_count + self.epsilon).log()
            self.transition_prob[1:, 1:] = (transition_counts + self.epsilon).log()
            self.emission_prob[:] = (emission_counts + self.epsilon).log()
            self._normalize_probabilities()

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
        if not continue_training: 
            self.random_init_log()
            self.running_counts = None
        assert self.log_scale
        
        logger.info("Running Stepwise EM log")
        sentences = list(inputs["input_ids"])
        for _ in tqdm(range(num_iter), "Stepwise EM training"):
            order = torch.randperm(len(sentences)).tolist()  # we need to shuffle every epoch
            for i in range(0, len(order), batch_size):
                batch = [sentences[j] for j in order[i : i + batch_size]]

                new_counts = self.baum_welch(batch, self.epsilon)

                # running = (1 - eta) * running + eta * new, in log space
                if self.running_counts is None:
                    self.running_counts = new_counts
                else:
                    eta = torch.tensor(eta_fn(self.cnt), dtype=torch.float64)
                    self.running_counts = tuple(
                        torch.logaddexp(torch.log(1 - eta) + old, torch.log(eta) + new)
                        for old, new in zip(self.running_counts, new_counts)
                    )
                self.cnt += 1

                # M-step from the running counts
                start_count, transition_counts, emission_counts = self.running_counts
                self.transition_prob[0, 1:] = start_count
                self.transition_prob[1:, 1:] = transition_counts
                self.emission_prob[:] = emission_counts
                self._normalize_probabilities()

    def viterbi(self, input_ids):
        """Run Viterbi decoding with probability-space HMM parameters.

        Implement this function from scratch. The partial implementation in
        the previous skeleton was a buggy placeholder and has intentionally
        not been retained.
        """
        assert not self.log_scale
        start_probs = self.transition_prob[0, 1:]
        A = self.transition_prob[1:, 1:]
 
        # forward pass 
        delta = [[start_probs[j] * self.emission_prob[j][input_ids[0]] for j in range(self.num_states)]]
        prev = [] # this will be an array of num_states x Timesteps, specifying the best way to get to this thing
 
        for obs in input_ids[1:]: 
            tmp_prev = [] 
            tmp_delta = []
            for j in range(self.num_states):
                best_prob = float('-inf')
                best = None
                for i, prev_prob in enumerate(delta[-1]):
                    prob = prev_prob * A[i][j]
                    if prob > best_prob: 
                        best_prob = prob
                        best = i
                tmp_prev.append(best)
                tmp_delta.append(best_prob * self.emission_prob[j][obs])
            delta.append(tmp_delta)
            prev.append(tmp_prev)
 
        res = [max(range(self.num_states), key=lambda s: delta[-1][s])]
        for i in range(len(prev) -1, -1, -1): 
            res.append(prev[i][res[-1]])
        return list(reversed(res))

    def viterbi_log(self, input_ids):
        """Run Viterbi decoding with log-space HMM parameters.

        Implement this function from scratch. The partial implementation in
        the previous skeleton was a buggy placeholder and has intentionally
        not been retained.
        """
        assert self.log_scale
        start_probs = self.transition_prob[0, 1:]
        A = self.transition_prob[1:, 1:]
 
        # forward pass 
        delta = start_probs + self.emission_prob[:, input_ids[0]]
        prev = []
        for obs in input_ids[1:]: 
            probs = delta[:, None] + A  # 2d array for the prob of each of the next points
            delta, best_prev = probs.max(dim=0)
            delta = delta + self.emission_prob[:, obs]
            prev.append(best_prev)
 
        res = [int(delta.argmax())]
        for i in range(len(prev) -1, -1, -1): 
            res.append(int(prev[i][res[-1]]))
        return list(reversed(res))