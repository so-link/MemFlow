"""
BLS (Broad Learning System) wrapper using the original BLS algorithm.

Matches the implementation from test_bls.py / BroadLearningSystem.py.
"""
import numpy as np
from sklearn import preprocessing
from numpy import random
from scipy import linalg as LA


def tansig(x):
    return (2 / (1 + np.exp(-2 * x))) - 1


def sparse_bls(A, b):
    lam = 0.001
    itrs = 50
    A = np.asarray(A)
    b = np.asarray(b)
    AA = A.T.dot(A)
    m = A.shape[1]
    n = b.shape[1]
    x1 = np.zeros([m, n])
    wk = x1
    ok = x1
    uk = x1
    L1 = np.linalg.inv(AA + np.eye(m))
    L2 = L1.dot(A.T).dot(b)
    for i in range(itrs):
        ck = L2 + L1.dot(ok - uk)
        ok = sparse_shrinkage(ck + uk, lam)
        uk = uk + ck - ok
        wk = ok
    return wk


def sparse_shrinkage(a, b):
    return np.maximum(a - b, 0) - np.maximum(-a - b, 0)


class BLS_Predictor:
    """BLS classifier wrapper using the original BLS algorithm (N1=10, N2=10, N3=500)."""

    def __init__(self, args):
        self.num_classes = getattr(args, 'class_num', 31)
        # Original BLS parameters
        self.N1 = 10   # nodes per mapping window
        self.N2 = 10   # number of mapping windows
        self.N3 = 500  # enhancement nodes
        self.s = 0.8   # shrink coefficient
        self.C = 2 ** -30  # regularization

        self._fitted = False
        self._beta_list = []        # Beta1OfEachWindow
        self._dist_max_min = []     # distOfMaxAndMin
        self._min_window = []       # minOfEachWindow
        self._weight_enhance = None # weightOfEnhanceLayer
        self._shrink_param = None   # parameterOfShrink
        self._W = None              # OutputWeight
        self._train_x_bias = None
        self._train_x_shape = None

    def _preprocess_data(self, data):
        """Scale data along axis=1 (feature-wise) to match original."""
        return preprocessing.scale(np.asarray(data, dtype=float), axis=1)

    def _add_bias(self, data):
        """Add bias column of 0.1."""
        return np.hstack([data, 0.1 * np.ones((data.shape[0], 1))])

    def src_train(self, src_data, src_label, iter=0):
        """Train BLS from scratch on source data.

        Uses the original BLS algorithm with sparse feature mapping,
        tansig enhancement, and pseudo-inverse output weights.
        """
        src_data = np.asarray(src_data, dtype=float)
        src_label = np.asarray(src_label).ravel()

        # Label one-hot encoding
        onehot = preprocessing.OneHotEncoder(sparse_output=False)
        train_y = onehot.fit_transform(src_label.reshape(-1, 1))

        # Preprocess data (scale axis=1)
        train_x = self._preprocess_data(src_data)
        self._train_x_shape = src_data.shape

        # Add bias
        FeatureOfInputDataWithBias = self._add_bias(train_x)

        # Feature mapping layer (N2 windows of N1 nodes each)
        OutputOfFeatureMappingLayer = np.zeros([train_x.shape[0], self.N2 * self.N1])
        Beta1OfEachWindow = []
        distOfMaxAndMin = []
        minOfEachWindow = []

        for i in range(self.N2):
            random.seed(i)
            weightOfEachWindow = 2 * random.randn(train_x.shape[1] + 1, self.N1) - 1
            FeatureOfEachWindow = np.dot(FeatureOfInputDataWithBias, weightOfEachWindow)
            scaler1 = preprocessing.MinMaxScaler(feature_range=(0, 1)).fit(FeatureOfEachWindow)
            FeatureOfEachWindowAfterPreprocess = scaler1.transform(FeatureOfEachWindow)
            betaOfEachWindow = sparse_bls(FeatureOfEachWindowAfterPreprocess, FeatureOfInputDataWithBias).T
            Beta1OfEachWindow.append(betaOfEachWindow)
            outputOfEachWindow = np.dot(FeatureOfInputDataWithBias, betaOfEachWindow)
            distOfMaxAndMin.append(np.max(outputOfEachWindow, axis=0) - np.min(outputOfEachWindow, axis=0))
            minOfEachWindow.append(np.min(outputOfEachWindow, axis=0))
            outputOfEachWindow = (outputOfEachWindow - minOfEachWindow[i]) / distOfMaxAndMin[i]
            OutputOfFeatureMappingLayer[:, self.N1 * i:self.N1 * (i + 1)] = outputOfEachWindow

        self._beta_list = Beta1OfEachWindow
        self._dist_max_min = distOfMaxAndMin
        self._min_window = minOfEachWindow
        self._feature_data = OutputOfFeatureMappingLayer

        # Enhancement layer
        InputOfEnhanceLayerWithBias = self._add_bias(OutputOfFeatureMappingLayer)
        if self.N1 * self.N2 >= self.N3:
            random.seed(67797325)
            weightOfEnhanceLayer = LA.orth(2 * random.randn(self.N2 * self.N1 + 1, self.N3)) - 1
        else:
            random.seed(67797325)
            weightOfEnhanceLayer = LA.orth(2 * random.randn(self.N2 * self.N1 + 1, self.N3).T - 1).T
        self._weight_enhance = weightOfEnhanceLayer

        tempOfOutputOfEnhanceLayer = np.dot(InputOfEnhanceLayerWithBias, weightOfEnhanceLayer)
        parameterOfShrink = self.s / np.max(tempOfOutputOfEnhanceLayer)
        self._shrink_param = parameterOfShrink
        OutputOfEnhanceLayer = tansig(tempOfOutputOfEnhanceLayer * parameterOfShrink)

        # Output layer
        InputOfOutputLayer = np.hstack([OutputOfFeatureMappingLayer, OutputOfEnhanceLayer])
        self._W = np.linalg.pinv(InputOfOutputLayer.T.dot(InputOfOutputLayer) +
                                 self.C * np.eye(InputOfOutputLayer.shape[1])).dot(
            InputOfOutputLayer.T).dot(train_y)
        self._fitted = True
        return self

    def predict(self, data):
        """Predict labels using the trained BLS model."""
        if not self._fitted:
            raise RuntimeError("BLS_Predictor not fitted yet.")
        data = np.asarray(data, dtype=float)
        test_x = self._preprocess_data(data)
        test_inputdata = self._add_bias(test_x)

        # Feature mapping for test
        OutputOfFeatureMappingLayerTest = np.zeros([test_x.shape[0], self.N2 * self.N1])
        for i in range(self.N2):
            betaOfEachWindow = self._beta_list[i]
            outputOfEachWindow = np.dot(test_inputdata, betaOfEachWindow)
            outputOfEachWindow = (outputOfEachWindow - self._min_window[i]) / self._dist_max_min[i]
            OutputOfFeatureMappingLayerTest[:, self.N1 * i:self.N1 * (i + 1)] = outputOfEachWindow

        # Enhancement for test
        InputOfEnhanceLayerWithBiasTest = self._add_bias(OutputOfFeatureMappingLayerTest)
        tempOfOutputOfEnhanceLayerTest = np.dot(InputOfEnhanceLayerWithBiasTest, self._weight_enhance)
        OutputOfEnhanceLayerTest = tansig(tempOfOutputOfEnhanceLayerTest * self._shrink_param)

        # Final output
        InputOfOutputLayerTest = np.hstack([OutputOfFeatureMappingLayerTest, OutputOfEnhanceLayerTest])
        predictLabel = InputOfOutputLayerTest.dot(self._W)
        # Decode: argmax of one-hot output
        return predictLabel.argmax(axis=1)

    def tgt_finetune(self, tgt_data, pseudo_labels=None):
        """Fine-tune on target data with pseudo-labels (re-trains from scratch)."""
        if pseudo_labels is None:
            pseudo_labels = self.predict(tgt_data)
        # Re-train on target data with pseudo-labels
        return self.src_train(tgt_data, pseudo_labels)
