import argparse
import os


def arg_parsing():
    argparser = argparse.ArgumentParser()
    ACTIONS = ["train-test", "test"]
    MODELS = [
        "hmm-mle",
        "hmm-EM",
        "hmm-sEM",
        "hmm-hardEM",
        "nhmm",
        "nhmm-chiu",
        "kmeans",
    ]
    TAGS = ["upos", "xpos"]
    argparser.add_argument(
        "action",
        choices=ACTIONS,
        help=f"action to perform. One of {'(' + '|'.join(ACTIONS) + ')'}",
        metavar="ACTION",
    )
    argparser.add_argument(
        "model",
        choices=MODELS,
        help=f"model and method to run. One of {'(' + '|'.join(MODELS) + ')'}",
        metavar="MODEL",
    )
    argparser.add_argument(
        "tag",
        choices=TAGS,
        help=f"part-of-speech tag to use. One of {'(' + '|'.join(TAGS) + ')'}",
        metavar="TAG",
    )
    argparser.add_argument(
        "--subset",
        dest="subset",
        type=_positive_int,
        default=None,
        help="maximum number of CoNLL-U lines to read; default: full dataset",
        metavar="INT",
    )
    argparser.add_argument(
        "--max-epochs",
        dest="max_epochs",
        nargs="+",
        type=_positive_int,
        default=[50],
        help="""training iterations; pass one value for a single run, or two
        values for (number of stages, iterations per stage). Default: 50""",
        metavar="INT",
    )
    argparser.add_argument(
        "--load-path",
        dest="load_path",
        type=_valid_dir_or_file_path,
        default=None,
        help="path to load the model checkpoint from for testing.",
        metavar="PATH",
    )
    argparser.add_argument(
        "--experiment-name",
        dest="experiment_name",
        required=True,
        help="Experiment name",
    )
    argparser.add_argument(
        "--word-embedding-path",
        dest="word_embedding_path",
        default=None,
        help="path to load precomputed BERT word embeddings in `.pkl` format.",
        metavar="PATH",
    )
    argparser.add_argument(
        "--sEM-alpha",
        dest="sEM_alpha",
        type=float,
        default=1.0,
        help="step-size exponent alpha for sEM; default: 1.0",
    )
    argparser.add_argument(
        "--batch-size",
        dest="batch_size",
        type=_positive_int,
        default=256,
        help="Batch size for sEM or neural HMM",
    )
    argparser.add_argument(
        "--nhmm-num-inner-loop-updates",
        dest="nhmm_num_inner_loop_updates",
        type=_positive_int,
        default=6,
        help="Number of inner loop updates for neural HMM",
    )
    argparser.add_argument(
        "--nhmm-hidden-dim",
        dest="nhmm_hidden_dim",
        type=_positive_int,
        default=128,
        help="Hidden dimension size for neural HMM",
    )
    argparser.add_argument(
        "--nhmm-dropout-rate",
        dest="nhmm_dropout_rate",
        type=_probability,
        default=0.5,
        help="State-dropout rate for Model 3; default: 0.5",
    )
    argparser.add_argument(
        "--model-for-embeddings",
        dest="model_for_embeddings",
        type=str,
        default="bert-base-uncased",
        choices=["bert-base-uncased"],
        help="BERT model required by Model 4",
    )
    argparser.add_argument(
        "--layer-for-embeddings",
        dest="layer_for_embeddings",
        type=str,
        default="last",
        choices=["first", "last", "middle"],
        help="Which layer to extract embeddings from",
    )
    argparser.add_argument(
        "--word-embedding-dim",
        dest="word_embedding_dim",
        type=_positive_int,
        default=None,
        help="Number of dimensions for word embeddings. Full dimensions by default.",
    )
    args = argparser.parse_args()
    if len(args.max_epochs) > 2:
        argparser.error("--max-epochs accepts at most two values")
    args = vars(args)
    return args


def _valid_dir_or_file_path(path: str):
    if not os.path.exists(path):
        raise argparse.ArgumentTypeError("file or directory not found")
    return os.path.abspath(path)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0.0 <= parsed < 1.0:
        raise argparse.ArgumentTypeError("value must be in the interval [0, 1)")
    return parsed
