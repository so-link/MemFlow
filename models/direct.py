from sklearn.neighbors import KNeighborsClassifier
import numpy as np

class Direct_Predictor:
    def __init__(self, args):
        # direct/pseudo direct approach uses KNN by default
        self.classifier = KNeighborsClassifier(n_neighbors=getattr(args, 'n_neighbors', 5))

    def src_train(self, src_data, src_label, iter=0):
        self.classifier.fit(np.asarray(src_data), np.asarray(src_label))
        return self.classifier

    def predict(self, data):
        return self.classifier.predict(np.asarray(data))

    def tgt_finetune(self, tgt_data, pseudo_labels=None):
        if pseudo_labels is None:
            pseudo_labels = self.predict(tgt_data)
        self.classifier.fit(np.asarray(tgt_data), np.asarray(pseudo_labels))
        return self.classifier
