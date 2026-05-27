from __future__ import absolute_import

from models.memflow import MemFlow_Predictor
from models.nby import NBY_Predictor 
from models.bag import BAG_Predictor 
from models.knn import KNN_Predictor 
from models.rfs import RFS_Predictor 
from models.bls import BLS_Predictor
from models.svm import SVM_Predictor
from models.dct import DCT_Predictor
from models.mlp import MLP_Predictor
from models.direct import Direct_Predictor
from models.xgb import XGB_Predictor

CLS_DICT = {'memflow': MemFlow_Predictor,
            'knn': KNN_Predictor,
            'bag': BAG_Predictor,
            'nby': NBY_Predictor,
            'rfs': RFS_Predictor,
            'bls': BLS_Predictor,
            'svm': SVM_Predictor,
            'dct': DCT_Predictor,
            'mlp': MLP_Predictor,
            'direct': Direct_Predictor,
            'xgb': XGB_Predictor}


def get_model(args):
    model_cls = CLS_DICT.get(args.model)
    if model_cls is None:
        raise ValueError(f'Unknown model: {args.model}')
    return model_cls(args)
