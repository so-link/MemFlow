

import argparse
import numpy as np
import time
import os
from sklearn.metrics import accuracy_score

from models import get_model
from utils import load_data, preprocess_data, save_results, save_acc_curve


# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------
DATASET_CONFIG = {
    'office': {'domain': ['amazon', 'dslr', 'webcam'], 'epoch': 40, 'class_num': 31},
    'office-home': {'domain': ['art', 'clipart', 'product', 'realworld'], 'epoch': 60, 'class_num': 65},
    'mnist': {'domain': ['svhn', 'mnist', 'usps'], 'epoch': 50, 'class_num': 10},
    'visda-c': {'domain': ['train', 'validation'], 'epoch': 20, 'class_num': 12},
}

# Models that concatenate source + target data with pseudo-labels during adaptation.
CONCAT_MODELS = {'svm', 'knn', 'bag', 'rfs', 'dct', 'direct', 'xgb', 'bls', 'mlp'}
# Models that use incremental or selective update during adaptation (no re-fit).
PARTIAL_FIT_MODELS = {'nby', 'memflow'}

# Models that need MNIST-specific data splitting (validation split).
NEEDS_MNIST_SPLIT = {'knn'}


# ---------------------------------------------------------------------------
# Data handling utilities
# ---------------------------------------------------------------------------
def apply_mnist_splitting(tag, traindata, trainlabel, testdata, testlabel):
    """
    Split MNIST test data into validation and test subsets.

    For digit adaptation tasks (SVHN->MNIST, etc.), the original per-model
    scripts split the target data so that a portion is held out as a validation
    set, which is used for reporting accuracy during self-supervised adaptation.

    Returns:
        (traindata, trainlabel, testdata, testlabel, validdata, validlabel)
    """
    validdata, validlabel = testdata, testlabel
    if tag == 's2m':
        traindata = traindata[:73257]
        trainlabel = trainlabel[:73257]
        validdata = testdata[-10000:]
        validlabel = testlabel[-10000:]
        testdata = testdata[:60000]
        testlabel = testlabel[:60000]
    elif tag == 'm2u':
        traindata = traindata[:60000]
        trainlabel = trainlabel[:60000]
        validdata = testdata[-1860:]
        validlabel = testlabel[-1860:]
        testdata = testdata[:7438]
        testlabel = testlabel[:7438]
    elif tag == 'u2m':
        traindata = traindata[:7438]
        trainlabel = trainlabel[:7438]
        validdata = testdata[-10000:]
        validlabel = testlabel[-10000:]
        testdata = testdata[:60000]
        testlabel = testlabel[:60000]
    return traindata, trainlabel, testdata, testlabel, validdata, validlabel


# ---------------------------------------------------------------------------
# Training / evaluation
# ---------------------------------------------------------------------------
def train_and_evaluate(args, model, traindata, trainlabel, testdata, testlabel,
                       epoch, tag, validdata=None, validlabel=None):
    """
    Unified training and evaluation for all framework-compatible models.

    Two adaptation strategies are supported:
    1. Concat-style   (CONCAT_MODELS): merge source + target data, re-fit.
    2. Partial/selective (PARTIAL_FIT_MODELS): incrementally update with target
       pseudo-labels only (e.g., Naive Bayes, MemFlow).
    """
    # ---- Direct transfer ----
    model.src_train(traindata, trainlabel)
    predict_label = model.predict(testdata)
    dt_acc = accuracy_score(testlabel, predict_label)
    print(f'Direct Accuracy: {dt_acc:.4f}')

    # Use validation data if provided (e.g., MNIST tasks with KNN)
    eval_data = validdata if validdata is not None else testdata
    eval_label = validlabel if validlabel is not None else testlabel

    da_y, train_time_y, test_time_y = [], [], []

    # ---- Self-supervised adaptation loop ----
    for i in range(epoch):
        predict_label = model.predict(testdata)

        start_train = time.time()

        if args.model in PARTIAL_FIT_MODELS:
            model.tgt_finetune(testdata, predict_label)
        else:
            # Concat source + target with pseudo-labels, then re-train from scratch
            combined_data = np.concatenate((traindata, testdata), axis=0)
            combined_label = np.concatenate((trainlabel, predict_label), axis=0)
            model.src_train(combined_data, combined_label)

        end_train = time.time()

        start_test = time.time()
        tes_label = model.predict(eval_data)
        da_acc = accuracy_score(eval_label, tes_label)
        end_test = time.time()

        # Per-class accuracy for VisDA-C (XGBoost-specific in original)
        if args.model == 'xgb' and tag in ('t2v', 'v2t'):
            from sklearn.metrics import confusion_matrix
            matrix = confusion_matrix(eval_label, tes_label)
            acc_per_class = matrix.diagonal() / matrix.sum(axis=1) * 100
            acc_str = ' '.join([str(np.round(a, 2)) for a in acc_per_class])
            print(f'  Class Acc: {acc_str}')

        train_time = end_train - start_train
        test_time = end_test - start_test
        da_y.append(da_acc)
        train_time_y.append(train_time)
        test_time_y.append(test_time)

        print(f'Epoch [{i+1:2d}/{epoch}]  Acc: {da_acc:.4f}  '
              f'Train: {train_time:.2f}s  Test: {test_time:.2f}s')

    # ---- Save results ----
    result_dir = f'{args.result_dir}/{args.dataset}/{args.model}'
    os.makedirs(result_dir, exist_ok=True)
    save_results(f'{result_dir}/{tag}.txt', dt_acc, da_y, train_time_y, test_time_y)
    save_acc_curve(f'{result_dir}/{tag}_acc.txt', dt_acc, da_y)

    # ---- Summary ----
    print(f'\nResults for [{tag}]  model={args.model}:')
    print(f'  Direct Transfer:         {dt_acc:.4f}')
    print(f'  Best Adaptation:         {np.max(da_y):.4f}')
    print(f'  Mean Training Time:      {np.mean(train_time_y):.4f}s')
    print(f'  Mean Testing Time:       {np.mean(test_time_y):.4f}s')
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Unified Domain Adaptation Training Framework')

    parser.add_argument('--dataset', type=str, required=True,
                        choices=list(DATASET_CONFIG.keys()))
    parser.add_argument('--model', type=str, required=True,
                        help='Model name: ' +
                             ', '.join(sorted(CONCAT_MODELS | PARTIAL_FIT_MODELS)))
    parser.add_argument('--base_path', type=str,
                        default='/hdd/sdb1/ldp/exp/features_of_dataset/shot_rest/dt')
    parser.add_argument('--result_dir', type=str, default='./results')

    # Shared model parameters
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--class_num', type=int, default=31)

    # MLP-specific parameters
    parser.add_argument('--hidden_dim', type=int, default=3096,
                        help='Hidden layer dimension (MLP)')

    # MemFlow-specific parameters
    parser.add_argument('--bottleneck', type=int, default=256,
                        help='Feature dimension / entrance neurons (MemFlow)')
    parser.add_argument('--hn', type=int, default=0,
                        help='Number of hub neurons (MemFlow)')
    parser.add_argument('--on', type=int, default=0,
                        help='Number of bridging neurons (MemFlow)')
    parser.add_argument('--indegree', type=int, default=1,
                        help='Indegree of bridge nodes (MemFlow)')
    parser.add_argument('--step', type=int, default=1,
                        help='Propagation steps (MemFlow)')
    parser.add_argument('--spiking', action='store_true', default=False,
                        help='Use spiking mode (MemFlow)')
    parser.add_argument('--rough', type=int, default=1,
                        help='Use rough approximation (MemFlow, 0 or 1)')
    parser.add_argument('--threshold', type=float, default=0.0,
                        help='Threshold for spiking mode (MemFlow)')
    parser.add_argument('--lr_rate', type=float, default=0.01,
                        help='Learning rate for incremental memorize (MemFlow)')
    parser.add_argument('--alpha', type=float, default=0.7,
                        help='Fuzzy balance parameter (MemFlow)')
    parser.add_argument('--beta', type=float, default=0.5,
                        help='Temperature parameter between batches (MemFlow)')
    parser.add_argument('--is_conf_used', action='store_true', default=False,
                        help='Use confidence weighting (MemFlow)')
    parser.add_argument('--beta1', type=float, default=0.0,
                        help='Incremental learning rate (MemFlow)')

    args = parser.parse_args()

    supported_models = CONCAT_MODELS | PARTIAL_FIT_MODELS
    if args.model not in supported_models:
        print(f'Error: unknown model "{args.model}". '
              f'Supported: {sorted(supported_models)}')
        return

    config = DATASET_CONFIG[args.dataset]
    domains = config['domain']
    epoch = config['epoch']
    do_mnist_split = (args.model in NEEDS_MNIST_SPLIT and args.dataset == 'mnist')

    print(f'Dataset: {args.dataset}  Model: {args.model}  Epochs: {epoch}')
    print('-' * 60)

    for src_idx in range(len(domains)):
        for tgt_idx in range(len(domains)):
            if src_idx == tgt_idx:
                continue
            source = domains[src_idx]
            target = domains[tgt_idx]
            tag = f'{source[:1]}2{target[:1]}'

            # Load and preprocess
            traindata, _, trainlabel, testdata, _, testlabel = load_data(
                tag, source, target, args.base_path)
            traindata, testdata = preprocess_data(traindata, testdata)

            # Use dataset-specific class_num (overrides default 31)
            args.class_num = config.get('class_num', args.class_num)

            # Create a fresh model per task pair (required by MemFlow which
            # maintains internal state, and safe for sklearn models since
            # src_train re-initializes the classifier).
            model = get_model(args)

            # MNIST data splitting
            validdata = validlabel = None
            if do_mnist_split:
                (traindata, trainlabel, testdata, testlabel,
                 validdata, validlabel) = apply_mnist_splitting(
                    tag, traindata, trainlabel, testdata, testlabel)

            train_and_evaluate(args, model, traindata, trainlabel,
                               testdata, testlabel, epoch, tag,
                               validdata, validlabel)

            print(f'Task {tag} finished.\n')


if __name__ == '__main__':
    main()
