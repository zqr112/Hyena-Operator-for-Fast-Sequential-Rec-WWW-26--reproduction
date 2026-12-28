# -*- coding: utf-8 -*-
"""给 ReChorus 的 GeneralModel 增加全库 softmax 交叉熵（CE）训练目标选项。
用法：python patch_ce_loss.py
默认 bpr，行为与原来完全一致；--loss_type ce 时训练阶段喂入全部物品，
损失为对全部 n_items 的交叉熵（正样本位于第 0 列），对应 HyenaRec 论文口径。
"""
import io
import os

P = r"D:\机器学习理论课大作业\code\ReChorus-master\src\models\BaseModel.py"

with io.open(P, "r", encoding="utf-8") as f:
    s = f.read()

if "--loss_type" in s:
    print("已打过补丁，跳过")
    raise SystemExit(0)

# 1) 参数
old_arg = """		parser.add_argument('--test_all', type=int, default=0,
							help='Whether testing on all the items.')
		return BaseModel.parse_model_args(parser)"""
new_arg = """		parser.add_argument('--test_all', type=int, default=0,
							help='Whether testing on all the items.')
		parser.add_argument('--loss_type', type=str, default='bpr',
							help='Training objective: bpr (sampled pairwise) or ce (full softmax over all items).')
		return BaseModel.parse_model_args(parser)"""
assert old_arg in s, "参数段落未匹配"
s = s.replace(old_arg, new_arg, 1)

# 2) 属性
old_init = """		self.test_all = args.test_all"""
new_init = """		self.test_all = args.test_all
		self.loss_type = args.loss_type"""
assert old_init in s
s = s.replace(old_init, new_init, 1)

# 3) 损失分支
old_loss = """		predictions = out_dict['prediction']
		pos_pred, neg_pred = predictions[:, 0], predictions[:, 1:]"""
new_loss = """		predictions = out_dict['prediction']
		if getattr(self, 'loss_type', 'bpr') == 'ce':
			# 全库 softmax 交叉熵：第 0 列为目标物品，其余列为全部候选
			target = torch.zeros(predictions.size(0), dtype=torch.long,
								 device=predictions.device)
			return F.cross_entropy(predictions, target)
		pos_pred, neg_pred = predictions[:, 0], predictions[:, 1:]"""
assert old_loss in s
s = s.replace(old_loss, new_loss, 1)

# 4) 训练阶段喂全部物品
old_ds = """			if self.phase != 'train' and self.model.test_all:
				neg_items = np.arange(1, self.corpus.n_items)
			else:"""
new_ds = """			if self.phase != 'train' and self.model.test_all:
				neg_items = np.arange(1, self.corpus.n_items)
			elif self.phase == 'train' and getattr(self.model, 'loss_type', 'bpr') == 'ce':
				neg_items = np.arange(1, self.corpus.n_items)
			else:"""
assert old_ds in s
s = s.replace(old_ds, new_ds, 1)

with io.open(P, "w", encoding="utf-8", newline="\n") as f:
    f.write(s)
print("补丁完成:", P)
