

# MemFlow: A Lightweight Forward Memorizing Framework for Quick Domain Adaptive Feature Mapping

-----


Paper Download: [CVPR2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Lv_MemFlow_A_Lightweight_Forward_Memorizing_Framework_for_Quick_Domain_Adaptive_CVPR_2026_paper.pdf) [ArXiv](https://arxiv.org/pdf/2402.14598v3)


### Framework

![image-20241231105153365](./figs/framework.png)

MemFlow includes the memory storage and the memory retrieval stages compared with brains

### Requirements

- python >= 3.6.8
- pytorch >=1.1.0
- torchvision >= 0.3.0
- numpy, scipy, sklearn, PIL, argparse






#### DAMap Trainning

***Example***：Finetune model on the **Office31** dataset
```shell
python test_models.py --dataset office --model memflow
```



