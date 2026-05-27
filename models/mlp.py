import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time


class FullyConnectedNuralNetwork(nn.Module):
    """Two-layer fully-connected network matching the original net.py architecture.

    Original: Linear(256 -> hidden_dim) + ReLU -> Linear(hidden_dim -> class_num) + Sigmoid
    """
    def __init__(self, in_features=256, hidden_dim=3096, class_num=31):
        super().__init__()
        self.hidden1 = nn.Sequential(
            nn.Linear(in_features=in_features, out_features=hidden_dim, bias=True),
            nn.ReLU())
        self.hidden3 = nn.Sequential(
            nn.Linear(in_features=hidden_dim, out_features=class_num, bias=True),
            nn.Sigmoid())

    def forward(self, x):
        fc1 = self.hidden1(x)
        output = self.hidden3(fc1)
        return output


class MLP_Predictor:
    """PyTorch MLP classifier for domain adaptation.

    Matches the original test_mlp.py implementation using
    FullyConnectedNuralNetwork, SGD (lr=0.1), CrossEntropyLoss,
    and batch_size=64. Supports GPU training.
    """

    def __init__(self, args):
        self.hidden_dim = getattr(args, 'hidden_dim', 3096)
        self.class_num = getattr(args, 'class_num', 31)
        self.batch_size = getattr(args, 'batch_size', 64)
        self.lr = 0.1
        self.src_epochs = 50   # epochs for direct transfer (original uses 50)
        self.adapt_epochs = 1  # per adaptation loop call
        self.device = self._get_device(args)

    def _get_device(self, args):
        gpu_id = getattr(args, 'gpu_id', 0)
        if torch.cuda.is_available():
            return torch.device(f'cuda:{gpu_id}')
        return torch.device('cpu')

    def _build_net(self, in_features):
        net = FullyConnectedNuralNetwork(
            in_features=in_features,
            hidden_dim=self.hidden_dim,
            class_num=self.class_num
        )
        return net.to(self.device)

    def _train_epochs(self, net, loader, epochs, desc='Training'):
        """Run full training loop for given number of epochs."""
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(net.parameters(), lr=self.lr)

        net.train()
        for epoch in range(epochs):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                outputs = net(batch_x)
                loss = loss_fn(outputs, batch_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    def src_train(self, src_data, src_label, iter=0):
        """Train network from scratch on source data (50 epochs)."""
        src_data = np.asarray(src_data, dtype=np.float32)
        src_label = np.asarray(src_label).ravel()

        in_features = src_data.shape[1]
        self._net = self._build_net(in_features)

        tensor_x = torch.from_numpy(src_data)
        tensor_y = torch.from_numpy(src_label).long()
        dataset = TensorDataset(tensor_x, tensor_y)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._train_epochs(self._net, loader, epochs=self.src_epochs,
                           desc='Direct Transfer')
        return self._net

    def predict(self, data):
        """Run inference and return numpy predictions."""
        data = np.asarray(data, dtype=np.float32)
        tensor_x = torch.from_numpy(data)
        dataset = TensorDataset(tensor_x, torch.zeros(len(data)))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)

        self._net.eval()
        all_preds = []
        with torch.no_grad():
            for batch_x, _ in loader:
                batch_x = batch_x.to(self.device)
                outputs = self._net(batch_x)
                preds = outputs.argmax(dim=1).cpu().numpy()
                all_preds.append(preds)
        return np.concatenate(all_preds)

    def tgt_finetune(self, tgt_data, pseudo_labels=None):
        """Re-train on target data with pseudo-labels (from scratch).

        Matches original adaptation logic: replaces training data with
        target pseudo-labels and re-trains from scratch.
        """
        if pseudo_labels is None:
            pseudo_labels = self.predict(tgt_data)
        # Re-train from scratch on target data with pseudo-labels
        return self.src_train(tgt_data, pseudo_labels)
