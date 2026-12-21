import csv
import logging
import os
import pickle
from typing import Optional, Tuple, Dict, List

import numpy as np
from sklearn.cluster import k_means
import torch
import torch.nn.functional as F
from transformers import BertTokenizerFast, BertModel
from datasets import DatasetDict
from tqdm import tqdm

from utils.preprocess_dataset import *
from utils.utils import calculate_v_measure, calculate_variation_of_information

logger = logging.getLogger()


class KmeansPipeline:
    def __init__(
        self,
        tag_name: str,
        max_epochs: List[int],
        save_path: str,
        subset: Optional[int] = None,
        word_embedding_path: Optional[str] = None,
        model_for_embeddings: str = "bert-base-uncased",
        layer_for_embeddings: str = "last",
        embedding_dim: Optional[int] = None,
    ) -> None:
        """K-means clustering pipeline for POS tagging.

        Args:
            tag_name: The name of the POS tag set to use (e.g., "upos" or "xpos").
            subset: The subset of the dataset to use.
            max_epochs: The maximum number of epochs to run the clustering.
            save_path: The path to save checkpoints and results.
            word_embedding_path: Optional path to precomputed word embeddings.
            model_for_embeddings: Huggingface model name for generating word embeddings.
            layer_for_embeddings: Which layer to extract embeddings from.
            embedding_dim: The dimension of the embeddings.
        """
        assert save_path is not None, "save_path should not be None"
        self.save_path = save_path
        self.checkpoint_path = os.path.join(self.save_path, "checkpoints")
        self.res_path = os.path.join(self.save_path, "results")
        os.makedirs(self.checkpoint_path, exist_ok=True)
        os.makedirs(self.res_path, exist_ok=True)
        self.max_epochs = max_epochs
        self.tag_mapping, obs_mapping, dataset_splits = self._load_dataset(
            tag_name, subset
        )
        self.dataset_splits = dataset_splits
        self.all_embeddings = []

        if word_embedding_path is None:
            logger.info(
                "Word embedding path is not provided. Generating word embeddings..."
            )
            embedding_save_path = os.path.join(save_path, "word_embedding.pkl")
            # TODO(Model 4): load BERT-base-uncased, align subword tokens back
            # to PTB words, pool and normalise their contextual embeddings, and
            # save the per-sentence arrays to `embedding_save_path`.
            self.all_embeddings = self.embed_sentences(model_for_embeddings, layer_for_embeddings, batch_size=32)
            with open(embedding_save_path, "wb") as f: 
                pickle.dump(self.all_embeddings, f)
            logger.info(f"Word embeddings saved to {embedding_save_path}")

        else:
            logger.info(f"Loading word embeddings from {word_embedding_path}...")
            with open(word_embedding_path, "rb") as f:
                self.all_embeddings = pickle.load(f)
            logger.info(f"Embeddings loaded.")

        self.lengths = [s.shape[0] for s in self.all_embeddings]
        self.all_embeddings = np.concatenate(self.all_embeddings, axis=0)

    def embed_sentences(self, model_name: str, layer: str, batch_size: int) -> List[np.ndarray]: 
        device = "cuda" if torch.cuda.is_available() else "cpu"

        tokenizer = BertTokenizerFast.from_pretrained(model_name)
        model = BertModel.from_pretrained(model_name).to(device)
        model.eval()

        layer_no = model.config.num_hidden_layers
        layer_index = {"first": 1, "middle": layer_no // 2, "last": layer_no}[layer]

        sentences = list(self.dataset_splits["train"]["form"])
        embeddings = []

        for start in tqdm(range(0, len(sentences), batch_size), "Embedding Sentences"):
            batch = sentences[start:start+batch_size]
            encoded = tokenizer(batch, is_split_into_words=True, padding=True, return_tensors="pt").to(device)
            with torch.no_grad(): 
                output = model(**encoded, output_hidden_states=True)
            hidden = output.hidden_states[layer_index].cpu()  #hidden basically specifies the tokens that we have 

            for i in range(len(batch)):
                # basically because we work in these batches, i allows us to index into out encoded, while index gives us the more general sentences index which we are working with. 
                word_ids = encoded.word_ids(i)

                word_fragments = [fragment_index for fragment_index, fragment_owner in enumerate(word_ids) if fragment_owner is not None]
                word_fragment_owners = torch.tensor([word_ids[i] for i in word_fragments])

                sentence_embeddings = torch.zeros(len(batch[i]), hidden.shape[-1])
                sentence_embeddings.index_add_(0, word_fragment_owners, hidden[i, word_fragments])
                subpiece_no = torch.bincount(word_fragment_owners, minlength=len(batch[i]))
                sentence_embeddings = sentence_embeddings / subpiece_no[:, None]

                embeddings.append(F.normalize(sentence_embeddings, dim=-1).numpy())
        return embeddings

    def _load_dataset(
        self, tag_name: str, subset: Optional[int] = None
    ) -> Tuple[Dict, Dict, DatasetDict]:
        logger.warning(f"Using {tag_name} as tag")
        # Load and wrap PTB dataset
        sentences, upos_set, xpos_set = load_ptb_dataset(line_num=subset)
        dataset = wrap_dataset(sentences)

        tag_mapping = {
            "upos": create_tag_mapping(upos_set),
            "xpos": create_tag_mapping(xpos_set),
        }[tag_name]
        obs_mapping = create_obs_mapping(sentences)

        def map_tag_and_token(examples):
            input_ids = []
            for token in examples["form"]:
                input_ids.append(obs_mapping[token])
            examples["input_ids"] = input_ids
            # Using UPoS as tags
            tags = []
            for tag in examples[tag_name]:
                tags.append(tag_mapping[tag])
            examples["tags"] = tags
            return examples

        dataset = dataset.map(map_tag_and_token, desc="Mapping tokens and tags")

        dataset_splits = DatasetDict({"train": dataset, "test": dataset})

        return tag_mapping, obs_mapping, dataset_splits

    def _run(self, max_iter: int) -> Tuple[List, np.ndarray]:
        """Run K-means clustering.

        Args:
            max_iter: Maximum number of iterations for K-means.

        Returns:
            pred_tags: List of predicted tags for each sentence.
            centroid: Centroids of the clusters.
        """
        # TODO(Model 4): cluster all word embeddings into one cluster per POS
        # tag, using a fixed random state for reproducibility, then split the
        # flat predictions back into sentences.
        
        centroid, labels, _ =  k_means(self.all_embeddings, n_clusters=len(self.tag_mapping), max_iter=max_iter, random_state=42)

        ends = np.cumsum(self.lengths)
        pred_tags = [tags.tolist() for tags in np.split(labels, ends[:-1])]
        return pred_tags, centroid


    def run_kmeans(self) -> None:
        """Run the K-means clustering pipeline."""
        logger.info("Running K-means...")

        # Outer loop for multiple epochs
        if len(self.max_epochs) > 1:
            for i in tqdm(range(self.max_epochs[0]), "Outer train loop"):
                pred_tags, centroid = self._run(self.max_epochs[1] * (i + 1))

                t_path = os.path.join(self.checkpoint_path, f"checkpoint_{i}.npy")
                logger.info(f"Saving K-means centroid to {t_path}")
                np.save(t_path, centroid)

                # Evaluation
                t_path = os.path.join(self.res_path, f"results_{i}.csv")
                with torch.no_grad():
                    self.eval(pred_tags, t_path, self.dataset_splits["test"])
        # Single run
        else:
            pred_tags, centroid = self._run(self.max_epochs[0])
            t_path = os.path.join(self.checkpoint_path, "checkpoint.npy")
            logger.info(f"Saving K-means centroid to {t_path}")
            np.save(t_path, centroid)

            # Evaluation
            t_path = os.path.join(self.res_path, "results.csv")
            with torch.no_grad():
                self.eval(pred_tags, t_path, self.dataset_splits["test"])

    def eval(
        self,
        labels,
        res_path,
        dataset_split,
    ):
        # Evaluate
        num_samples = len(dataset_split)
        results = []
        homo_sum = 0.0
        comp_sum = 0.0
        v_score_sum = 0.0
        vi_sum = 0.0
        normalized_vi_sum = 0.0
        true_labels = torch.tensor([])
        pred_labels = torch.tensor([])
        for i, example in enumerate(
            tqdm(dataset_split, "Evaluating K-means...", num_samples)
        ):
            forms = example["form"]
            true_tags = example["tags"]
            pred_tags = labels[i]

            sentence = " ".join(forms)

            # Compute per-example V-measure and VI
            homo_score, comp_score, v_score = calculate_v_measure(true_tags, pred_tags)
            vi, normalized_vi = calculate_variation_of_information(true_tags, pred_tags)

            homo_sum += homo_score
            comp_sum += comp_score
            v_score_sum += v_score
            vi_sum += vi
            normalized_vi_sum += normalized_vi
            results.append(
                [i + 1, sentence, vi, normalized_vi, homo_score, comp_score, v_score]
            )

            # Record true and predicted labels for computing whole-dataset V-measure and VI
            true_labels = torch.hstack([true_labels, torch.tensor(true_tags)])
            pred_labels = torch.hstack([pred_labels, torch.tensor(pred_tags)])

        # Compute whole-dataset V-measure and VI
        logger.info("Computing whole-dataset V-measure")
        homo_score_whole, comp_score_whole, v_score_whole = calculate_v_measure(
            true_labels.tolist(), pred_labels.tolist()
        )
        logger.info("Computing whole-dataset VI")
        vi_whole, normalized_vi_whole = calculate_variation_of_information(
            true_labels.tolist(), pred_labels.tolist()
        )

        logger.info(
            f"| Homogeneity score: {homo_score_whole}\n"
            f"| Completeness score: {comp_score_whole}\n"
            f"| V-measure: {v_score_whole}\n"
            f"| Variation of information: {vi_whole}\n"
            f"| Normalized VI: {normalized_vi_whole}\n"
        )

        # Save results to CSV
        logger.info(f"Saving results to {res_path}")
        with open(res_path, "w+", encoding="UTF8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "id",
                    "sentence",
                    "VI",
                    "normalized-VI",
                    "homogeneity",
                    "completeness",
                    "V-score",
                ]
            )
            # Save whole-dataset results as id==0
            writer.writerow(
                [
                    0,
                    "-",
                    vi_whole,
                    normalized_vi_whole,
                    homo_score_whole,
                    comp_score_whole,
                    v_score_whole,
                ]
            )
            # Save per-example results
            writer.writerows(results)
