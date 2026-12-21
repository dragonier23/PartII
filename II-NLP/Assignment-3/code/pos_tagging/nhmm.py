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
        # in general, we need: the neural net representing the transition, 
        self.reset() 

    def reset(self): 
        self.emission_net = nn.Sequential(
            nn.Embedding(self.num_states, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.num_obs),
        )
        nn.init.normal_(self.emission_net[2].weight)  # We initialise the word embeddings with a random value between 0 and 1 per the paper

        self.transition_net = nn.Sequential(
            nn.Embedding(1, self.hidden_dim),
            nn.Linear(self.hidden_dim, self.num_states * self.num_states),
        )
        self.start_net = nn.Sequential(
            nn.Embedding(1, self.hidden_dim),
            nn.Linear(self.hidden_dim, self.num_states),
        )

        self.network = nn.ModuleList(
            [self.emission_net, self.transition_net, self.start_net]
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters())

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
        # With this, we effectively convert the neural net outputs into plain matrices whichw we already know how to work with. 
        N = self.num_states
        all_states = torch.arange(N, device=self.device)
        query_id = torch.zeros(1, dtype=torch.long, device=self.device)

        emission = self.emission_net(all_states) 
        transition = self.transition_net(query_id).view(N, N)
        start = self.start_net(query_id).view(N) 

        return (
            torch.log_softmax(start, dim=-1),
            torch.log_softmax(transition, dim=-1),
            torch.log_softmax(emission, dim=-1),
        )

    def log_likelihood(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        start, transition, emission = self.get_probabilities()
        batch_size, max_length = input_ids.shape
        words = emission.T[input_ids]  # gets us a matrix representing the probability of each state, for each word in each sentence in the batch size (batch_size, max_length, num_states)

        A = [start + words[:, 0]] # this will be an array, where each of the elements is an tensor of length batch_size, and each of the elements is itself a tensor of size N 
        for t in range(1, max_length):
            scores = A[-1][:, :, None] + transition
            log_prob = torch.logsumexp(scores, dim=1) + words[:, t]
            A.append(log_prob)
        A = torch.stack(A, dim=1)  # (B, T, N)

        # handle the padding
        rows = torch.arange(batch_size, device=input_ids.device)
        last = A[rows, lengths.long() - 1]
        return torch.logsumexp(last, dim=-1)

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
        if not continue_training:
            self.reset()

        logger.info("Training neural HMM")
        loader = DataLoader(
            inputs,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self.collate_batch,
        )
        for epoch in range(epochs):
            total = 0.0
            for input_ids, lengths in tqdm(loader, f"NHMM epoch {epoch + 1}/{epochs}"):
                previous = None
                for _ in range(self.num_inner_loop_updates):
                    loss = -self.log_likelihood(input_ids, lengths).mean()
                    # stop early if the likelihood has converged
                    if previous is not None and abs(loss.item() - previous) < 1e-4 * previous:
                        break
                    previous = loss.item()
                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.network.parameters(), 5.0)
                    self.optimizer.step()
                total += loss.item() * len(lengths)
            logger.info(f"Epoch {epoch + 1}: mean loss {total / len(inputs):.3f}")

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
        # forward pass 
        delta = start_probs + emission_probs[:, input_ids[0]]
        prev = []
        for obs in input_ids[1:]: 
            probs = delta[:, None] + transition_probs  # 2d array for the prob of each of the next points
            delta, best_prev = probs.max(dim=0)
            delta = delta + emission_probs[:, obs]
            prev.append(best_prev)
 
        res = [int(delta.argmax())]
        for i in range(len(prev) -1, -1, -1): 
            res.append(int(prev[i][res[-1]]))
        return list(reversed(res))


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
