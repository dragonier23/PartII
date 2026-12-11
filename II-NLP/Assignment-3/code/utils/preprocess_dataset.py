import logging
from pathlib import Path

from datasets import Dataset

logger = logging.getLogger()
DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[1] / "ptb-train.conllu"


def load_ptb_dataset(filename=None, line_num=None):
    if line_num is not None and line_num <= 0:
        raise ValueError("line_num must be a positive integer")
    if filename is None:
        filename = DEFAULT_DATASET_PATH

    sentences = []
    tokens = {"idx": [], "form": [], "upos": [], "xpos": [], "head": [], "deprel": []}
    upos_set = set([])
    xpos_set = set([])
    truncated = False
    with open(filename, "r") as f:
        for i, line in enumerate(f):
            if line_num is not None and i >= line_num:
                truncated = True
                break

            if line.strip() == "":
                if not tokens["idx"]:
                    continue

                sentences.append(tokens.copy())
                upos_set.update(tokens["upos"])
                xpos_set.update(tokens["xpos"])
                tokens = {
                    "idx": [],
                    "form": [],
                    "upos": [],
                    "xpos": [],
                    "head": [],
                    "deprel": [],
                }
                continue

            fields = line.rstrip("\n").split("\t")
            if len(fields) != 10:
                raise ValueError(f"Invalid CoNLL-U row at line {i + 1}: expected 10 fields")
            idx, form, lemma, upos, xpos, feats, head, deprel, deps, misc = fields
            tokens["idx"].append(idx)
            tokens["form"].append(form)
            tokens["upos"].append(upos)
            tokens["xpos"].append(xpos)
            tokens["head"].append(head)
            tokens["deprel"].append(deprel)

    # Preserve a final complete sentence even when the file has no blank line.
    # When a line-limited subset cuts through a sentence, discard that partial
    # sentence instead of training on a truncated sequence.
    if tokens["idx"] and not truncated:
        sentences.append(tokens.copy())
        upos_set.update(tokens["upos"])
        xpos_set.update(tokens["xpos"])

    if not sentences:
        raise ValueError(
            "No complete sentences were loaded; increase line_num or check the dataset"
        )

    logger.info(f"| Number of sentences: {len(sentences)}")

    return sentences, list(upos_set), list(xpos_set)


def wrap_dataset(sentences):
    dataset = Dataset.from_list(sentences)
    return dataset


def create_tag_mapping(tags):
    return {tag: i for i, tag in enumerate(sorted(tags))}


def create_obs_mapping(sentences):
    obs = {}
    cnt = 0
    for sentence in sentences:
        tokens = sentence["form"]
        for token in tokens:
            if token not in obs:
                obs[token] = cnt
                cnt += 1
    return obs
