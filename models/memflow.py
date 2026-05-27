"""
MemFlow: A Lightweight Forward Memorizing Framework for Quick Domain Adaptive Feature Mapping.

This module implements the information propagation network used in MemFlow.
Each node has a memory pool, a candidate pool, and an output pool to represent
signals as a map of <signal, value>.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Threshold(nn.Module):
    def __init__(self, threshold=0):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, reverse=False):
        if reverse:
            return torch.where(x <= self.threshold, x, torch.zeros_like(x))
        return torch.where(x >= self.threshold, x, torch.zeros_like(x))


class MemFlow:
    """MemFlow: information propagation network with memory pools."""

    def __init__(self, en, hn, on, num_classes, indegree, step, spiking,
                 threshold=0, rough=True, proj=True):
        if not proj:
            hn = 0
            on = 0
        self.n = en + hn + on          # total number of neurons
        self.en = en                   # entrance neurons
        self.hn = hn                   # hub neurons
        self.on = on                   # bridging neurons
        self.num_classes = num_classes
        self.p_step = step             # propagation iterations
        self.K = indegree              # indegree of each node
        self.spiking = spiking
        self.rough = rough
        self.proj = proj

        self.memory_pool = None
        self.candidate_pool = None
        self.output_pool = None
        self.thresholds = Threshold(threshold)

        # Gaussian distribution statistics
        self.sta_u = torch.zeros((self.n, self.num_classes), device='cuda')
        self.sta_d = torch.zeros((self.n, self.num_classes), device='cuda')
        self.sta_u_temp = torch.zeros((self.n, self.num_classes), device='cuda')
        self.sta_d_temp = torch.zeros((self.n, self.num_classes), device='cuda')

        # Random graph adjacency matrix
        self.M = None
        self.init_graph(self.n, self.K)

        self.diff_list = []

    def init_graph(self, n, k):
        """Initialize the random graph adjacency matrix."""
        self.M = torch.zeros((n, n), device='cuda')
        # Dense connections: entrance -> hub
        for j in range(self.en, self.en + self.hn):
            for i in range(self.en):
                self.M[i][j] = 1 - 2 * np.random.rand()
        # Sparse connections: other -> bridge
        for j in range(self.en + self.hn, self.n):
            for _ in range(k):
                i = int(np.random.rand() * self.n)
                self.M[i][j] = 1 - 2 * np.random.rand()

    def propagate(self, v):
        """Propagate signal through the graph."""
        if not self.proj:
            self.memory_pool = v
            return v
        bs = v.shape[0]
        ex = self.hn + self.on
        self.memory_pool = F.pad(v, (0, ex), value=0)
        self.candidate_pool = self.memory_pool.clone()
        self.output_pool = self.memory_pool.clone()

        for _ in range(self.p_step - 1):
            if self.spiking:
                self.candidate_pool += torch.mm(self.output_pool, self.M)
                self.output_pool = self.thresholds(self.candidate_pool)
                self.candidate_pool = self.thresholds(self.candidate_pool, reverse=True)
                self.memory_pool = self.memory_pool + self.output_pool
            else:
                self.candidate_pool += torch.mm(self.output_pool, self.M)
                self.output_pool = self.candidate_pool
                self.memory_pool = self.memory_pool + self.output_pool
        return self.memory_pool

    def memorize(self, c):
        """Store class statistics from current memory pool."""
        self.sta_u[:, c] = self.memory_pool.mean(dim=0)
        self.sta_d[:, c] = self.memory_pool.var(dim=0)

    def memorize_incre(self, c, lrate):
        """Incrementally update class statistics."""
        beta = lrate
        self.sta_u[:, c] = (self.sta_u[:, c] * beta
                            + self.memory_pool.mean(dim=0) * (1 - beta))
        self.sta_d[:, c] = (self.sta_d[:, c] * beta
                            + self.memory_pool.var(dim=0) * (1 - beta))

    def start_memorize_temp(self):
        """Backup current statistics for temporary update."""
        self.sta_u_temp = self.sta_u.clone()
        self.sta_d_temp = self.sta_d.clone()

    def memorize_sel(self, c, beta, alpha, is_conf_used):
        """Selectively memorize using pseudo-label confidence."""
        if self.rough:
            prob, conf = self.Gaussian_rough(alpha, is_conf_used)
        else:
            prob, conf = self.Gaussian_wo_rough(alpha, is_conf_used)

        bs = prob.shape[0]
        n = self.memory_pool.shape[1]

        conf[0][:] = 0.001
        conf_sum = conf.sum(dim=0)

        if is_conf_used:
            u = (self.memory_pool * conf).sum(dim=0) / conf_sum
        else:
            u = self.memory_pool.sum(dim=0) / self.memory_pool.shape[0]

        uu = torch.repeat_interleave(u.unsqueeze(dim=0), repeats=bs, dim=0)
        d = ((self.memory_pool - uu) ** 2 * conf).sum(dim=0) / conf_sum

        self.sta_u_temp[:, c] = self.sta_u_temp[:, c] * beta + u * (1 - beta)
        self.sta_d_temp[:, c] = self.sta_d_temp[:, c] * beta + d * (1 - beta)
        return self.memory_pool

    def merge_memory(self, beta):
        """Merge temporary statistics into main statistics."""
        self.sta_u = self.sta_u * beta + self.sta_u_temp * (1 - beta)
        self.sta_d = self.sta_d * beta + self.sta_d_temp * (1 - beta)

    def Gaussian_wo_rough(self, alpha, is_conf_used):
        """Gaussian prediction without rough approximation."""
        u = self.sta_u
        dd = self.sta_d
        x = self.memory_pool

        class_num = u.shape[1]
        bs = x.shape[0]

        x = torch.repeat_interleave(x.unsqueeze(2), repeats=class_num, dim=2)
        u = torch.repeat_interleave(u.unsqueeze(0), repeats=bs, dim=0)
        dd = torch.repeat_interleave(dd.unsqueeze(0), repeats=bs, dim=0)

        d1 = 1e-8
        er = torch.exp(-(x - u) ** 2 / (2 * dd + d1))

        sum1 = er.sum(dim=2)
        sum1 = torch.repeat_interleave(sum1.unsqueeze(2), repeats=class_num, dim=2)
        er = er / (sum1 + 0.00001)
        conf, _ = torch.max(er, dim=2)

        conf_ext = torch.repeat_interleave(conf.unsqueeze(2), repeats=class_num, dim=2)

        if is_conf_used:
            prob1 = er * conf_ext
        else:
            prob1 = er
        prob1 = prob1.sum(dim=1)
        return prob1, conf

    def Gaussian(self, alpha, is_conf_used):
        """Standard Gaussian prediction."""
        u = self.sta_u
        dd = self.sta_d
        x = self.memory_pool

        class_num = u.shape[1]
        bs = x.shape[0]

        x = torch.repeat_interleave(x.unsqueeze(2), repeats=class_num, dim=2)
        u = torch.repeat_interleave(u.unsqueeze(0), repeats=bs, dim=0)
        dd = torch.repeat_interleave(dd.unsqueeze(0), repeats=bs, dim=0)

        er = torch.exp(-(x - u) ** 2 / (2 * dd))
        er = er * 1.0 / torch.sqrt(2 * math.pi * dd)
        conf, _ = torch.max(er, dim=2)
        sum_ = er.sum(dim=2)
        sum_ = torch.repeat_interleave(sum_.unsqueeze(2), repeats=class_num, dim=2)
        er = er / (sum_ + 0.00001)
        conf_ext = torch.repeat_interleave(conf.unsqueeze(2), repeats=class_num, dim=2)

        if is_conf_used:
            prob = er * conf_ext
        else:
            prob = er
        prob = prob.sum(dim=1)
        return prob, conf

    def Gaussian_rough(self, alpha, is_conf_used):
        """Gaussian prediction with rough approximation.

        Matches the original EMN.py implementation:
        - Splits into entrance nodes (first 256) and bridge nodes
        - Uses d1/d2 for different variance damping per group
        - Combines with alpha: prob = prob1 * alpha + prob2 * (1 - alpha)
        """
        u = self.sta_u
        dd = self.sta_d
        x = self.memory_pool

        class_num = u.shape[1]
        bs = x.shape[0]

        x = torch.repeat_interleave(x.unsqueeze(2), repeats=class_num, dim=2)
        u = torch.repeat_interleave(u.unsqueeze(0), repeats=bs, dim=0)
        dd = torch.repeat_interleave(dd.unsqueeze(0), repeats=bs, dim=0)

        bound = 256
        x1 = x[:, :bound, :]
        u1 = u[:, :bound, :]
        dd1 = dd[:, :bound, :]
        x2 = x[:, bound:, :]
        u2 = u[:, bound:, :]
        dd2 = dd[:, bound:, :]

        d1 = torch.mean(dd) / 20
        d2 = torch.mean(dd) / 3

        er1 = torch.exp(-(x1 - u1) * (x1 - u1) / (2 * dd1 + d1))
        er1 = er1 * torch.sqrt(d1 / (2 * dd1 + d1)) / 2

        er = torch.exp(-(x - u) * (x - u) / (2 * dd + d2))
        er = er * torch.sqrt(d2 / (2 * dd + d2)) / 2

        er2 = er[:, bound:, :]

        conf, _ = torch.max(er, dim=2)

        sum1 = er1.sum(dim=2)
        sum2 = er2.sum(dim=2)

        sum1 = torch.repeat_interleave(sum1.unsqueeze(2), repeats=class_num, dim=2)
        sum2 = torch.repeat_interleave(sum2.unsqueeze(2), repeats=class_num, dim=2)

        er1 = er1 / (sum1 + 0.00001)
        er2 = er2 / (sum2 + 0.00001)

        conf_ext = torch.repeat_interleave(conf.unsqueeze(2), repeats=class_num, dim=2)

        if is_conf_used:
            prob1 = er1 * conf_ext[:, :bound, :]
            prob2 = er2 * conf_ext[:, bound:, :]
        else:
            prob1 = er1
            prob2 = er2

        prob1 = prob1.sum(dim=1)
        prob2 = prob2.sum(dim=1)
        prob = prob1 * alpha + prob2 * (1 - alpha)
        return prob, conf

    def predict(self, x, alpha, is_conf_used, new=False):
        """Predict class probabilities for input x."""
        self.propagate(x)
        if self.rough:
            prob, _ = self.Gaussian_rough(alpha, is_conf_used)
        else:
            prob, _ = self.Gaussian_wo_rough(alpha, is_conf_used)
        return prob


# ---------------------------------------------------------------------------
# Unified framework wrapper
# ---------------------------------------------------------------------------
class MemFlow_Predictor:
    """
    MemFlow wrapper compatible with the unified training framework.

    Converts between numpy (framework) and torch/cuda (MemFlow) interfaces.
    Adaptation strategy: learns source distribution via src_train, then
    adapts to target via tgt_finetune (selective memorization with pseudo-labels).
    """

    def __init__(self, args):
        np.random.seed(11)
        self.args = args
        self.num_classes = args.class_num
        en = args.bottleneck
        hn = args.hn
        on = args.on
        indegree = args.indegree
        step = args.step
        spiking = args.spiking
        rough = bool(args.rough) if hasattr(args, 'rough') else True
        threshold = getattr(args, 'threshold', 0)

        # Build the real MemFlow graph
        self.graph = MemFlow(en, hn, on, self.num_classes, indegree,
                             step, spiking, threshold, rough)

        # MemFlow-specific hyper-parameters
        self.alpha = args.alpha
        self.beta = args.beta
        self.is_conf_used = getattr(args, 'is_conf_used', False)
        self.beta1 = getattr(args, 'beta1', 0.0)

    def src_train(self, src_data, src_label, iter=0):
        """Train on source data by propagating and memorizing per class."""
        src_data = torch.tensor(np.asarray(src_data), dtype=torch.float, device='cuda')
        src_label = torch.tensor(np.asarray(src_label), dtype=torch.long, device='cuda')

        for c in range(self.num_classes):
            dim = torch.where(src_label == c)[0]
            v = src_data[dim]
            if v.shape[0] == 0:
                continue
            self.graph.propagate(v)
            self.graph.memorize(c)
        return self.graph

    def predict(self, data):
        """Predict labels. Returns numpy array of class indices."""
        data = torch.tensor(np.asarray(data), dtype=torch.float, device='cuda')
        prob = self.graph.predict(data, self.alpha, self.is_conf_used)
        return prob.argmax(dim=1).cpu().numpy()

    def tgt_finetune(self, tgt_data, pseudo_labels=None):
        """
        Adapt to target domain by selective memorization with pseudo-labels.
        Uses the provided pseudo-labels (or self-predicts if None) to update
        Gaussian statistics per class via confidence-weighted memorization.
        """
        tgt_data = torch.tensor(np.asarray(tgt_data), dtype=torch.float, device='cuda')

        if pseudo_labels is not None:
            src_predict = torch.tensor(np.asarray(pseudo_labels), dtype=torch.long, device='cuda')
        else:
            prob = self.graph.predict(tgt_data, self.alpha, self.is_conf_used)
            src_predict = prob.argmax(dim=1)

        for c in range(self.num_classes):
            dim = torch.where(src_predict == c)[0]
            v = tgt_data[dim]
            if v.shape[0] == 0:
                continue
            self.graph.start_memorize_temp()
            self.graph.propagate(v)
            self.graph.memorize_sel(c, self.beta, self.alpha, self.is_conf_used)
            self.graph.merge_memory(self.beta)
        return self.graph
